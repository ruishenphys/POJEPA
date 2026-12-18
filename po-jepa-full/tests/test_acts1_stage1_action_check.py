"""ACTS1: tools/action_check.py on the Stage 1 arms and data settings (docs/segments/ACTS1.md).

The Stage 1 preregistration (8.2.1) reads r_col = overall["relative_shift:swap"] of `run --split validation` for every
run. The quantity itself is pinned by tests/test_act_action_check.py; this file checks what Stage 1 adds:

  data     double_well~encoder=vjepa21,prand=train and pendulum~encoder=vjepa21,prand=train,tubelet=pair (fake encoder,
           40 trajectories): the truth's counterfactual end states use each trajectory's own drawn parameters;
  arms     A1-A7 as the job table builds them (docs/segments/STAGE1.md section 3): every arm's real model class is run
           through tool.evaluate; every value is recomputed here with numpy from the recorded predictions, the actions
           the model was given are recomputed from the recorded paths, and r_col is summed by hand;
  jobs     the tool rebuilds each arm's training variant from job.json alone;
  status   the report of a diverged or consistency-stopped training (preregistration section 7, note 4 item 20,
           note 5 item 27), exit codes 3 and 4;
  refs     tools/reference_predictors.py action-check on the validation split of a Stage 1 dataset.
Expected numbers are recomputed here (LN distances, RK4 of the double-well field written out, sums and ratios by hand).
"""

import copy
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from po_jepa import ac_baseline, datasets, encoders, systems, variants
from po_jepa.runtime import action_check, cache, checks, comparison, data, v7jobs, workflow
from po_jepa.runtime.addon import calibration
from test_s25c_long_horizon import _clean_env, active  # noqa: F401
from test_inv_readout_inverse import ENVS
from test_scale import main_structure

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
EPS = 1e-5
STAGE1 = {"double_well": "encoder=vjepa21,prand=train", "pendulum": "encoder=vjepa21,prand=train,tubelet=pair"}
SPECS = {scene: datasets.parse(f"{scene}~{variant}:40") for scene, variant in STAGE1.items()}
VAL_IDS = tuple(range(32, 36))
TIER = "3m"
# arm: (condition, structure, space structure, multires); docs/segments/STAGE1.md section 3 (A5 only on double_well)
ARMS = {"A1": ("po_jepa_full", "lf", "inv-nyq", None), "A2": ("po_jepa_no_consistency", "lf", "inv-nyq", None),
        "A3": ("matched_transformer", "lf", "inv-nyq", None), "A4": ("transformer_consistency", "lf", "inv-nyq", None),
        "A5": ("matched_transformer", None, None, "1"), "A6": ("jepa_wm_small", "lf", "inv-nyq", None),
        "A7": ("po_jepa_full", "lf", "inv-nyq-dg", None)}
CASES = [(scene, arm) for arm in ARMS for scene in STAGE1 if not (arm == "A5" and scene != "double_well")]
SIGMA_Z, LAMBDA_S, LAMBDA_T = 1.0, 4.0, .03


def _tool(name):
    sys.path.insert(0, str(ROOT/"tools"))
    spec = importlib.util.spec_from_file_location(f"{name}_tool", ROOT/f"tools/{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def _encode(out, scene, splits):
    args = ["--system", scene, "--variant", STAGE1[scene], "--trajectories", "40", "--output", str(out)]
    for mode, extra in (("encode", ["--fake-encoder", "--device", "cpu", "--splits", splits]), ("finalize", ["--splits", splits])):
        r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), mode, *args, *extra],
                           env=_clean_env(), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
    return out


def _as_real(original):
    """The fake cache read as one made with the weights registered for the active dataset's encoder (V-JEPA 2.1 here)."""
    def as_real(path, m, sha):
        m = copy.deepcopy(m); weights = encoders.checkpoint_sha256()
        m["generation"].update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=weights,
                               encoder_load_report=dict(sha256=weights, encoder_key="target_encoder", strict=True,
                                                        missing_keys=[], unexpected_keys=[]))
        return original(path, m, sha)
    return as_real


@pytest.fixture
def real21(monkeypatch):
    monkeypatch.setattr(cache, "_read_v7_cache", _as_real(cache._read_v7_cache))
    monkeypatch.setattr(cache, "_VERIFIED_CACHE", {})


@pytest.fixture(scope="module")
def stage1_data(tmp_path_factory):
    """{scene: dict(features, truth)}: the fake caches (double_well with its train split for the reference fit) and the
    validation truth written once by the tool (the real patch is applied by hand for the module scope)."""
    root = tmp_path_factory.mktemp("acts1")
    out = {scene: dict(features=_encode(root/scene, scene, "train,validation" if scene == "double_well" else "validation"),
                       truth=root/f"{scene}-validation.json") for scene in STAGE1}
    original, old_spec, old_env, old_verified = cache._read_v7_cache, datasets.active(), dict(os.environ), dict(cache._VERIFIED_CACHE)
    cache._read_v7_cache = _as_real(original)
    cache._VERIFIED_CACHE.clear()
    try:
        tool = _tool("action_check")
        for scene in STAGE1:
            tool.main(["truth", "--system", scene, "--variant", STAGE1[scene], "--trajectories", "40", "--features",
                       str(out[scene]["features"]), "--split", "validation", "--output", str(out[scene]["truth"])])
    finally:
        cache._read_v7_cache = original
        cache._VERIFIED_CACHE.clear(); cache._VERIFIED_CACHE.update(old_verified)
        os.environ.clear(); os.environ.update(old_env)
        datasets._set_for_tests(old_spec)
    return out


def arm_env(monkeypatch, arm):
    """The environment run.py gives the arm's training (variant switches only), as the Stage 1 job table writes it."""
    condition, structure, space, multires = ARMS[arm]
    main_structure(monkeypatch, TIER)
    for name, value in ((checks.STRUCTURE_ENV, structure), (checks.SPACE_STRUCTURE_ENV, space), (checks.MULTIRES_ENV, multires)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    return condition


@pytest.fixture
def stage1(monkeypatch, tmp_path, active):
    """setup(scene, arm) -> condition: v7 protocol, 20000 updates, the Stage 1 dataset, the arm's variant, and
    calibration files in the temporary directory (lifted-flow roots record lambda_t = 0)."""
    from po_jepa.runtime import workflow
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    monkeypatch.setenv(checks.UPDATES_ENV, "20000")
    monkeypatch.setenv(checks.SEED_ENV, "1703")
    monkeypatch.setattr(os, "environ", dict(os.environ))

    def setup(scene, arm):
        active(SPECS[scene])
        condition = arm_env(monkeypatch, arm)
        monkeypatch.delenv(checks.MULTIRES_ENV, raising=False)   # the -mr1 root reads the current-structure calibration (no switch)
        base = tmp_path/f"cal-{scene}-{arm}.yaml"
        monkeypatch.setattr(checks, "v7_calibration_path", lambda variant=None: base)
        lifted = ARMS[arm][1] == "lf"
        workflow.write_v7_calibration(dict(sigma_z=SIGMA_Z, time_weight=0. if lifted else LAMBDA_T, space_weight=LAMBDA_S, rho=1.0), "test")
        addon = tmp_path/f"addon-{scene}-{arm}.yaml"
        monkeypatch.setattr(calibration, "addon_calibration_path", lambda: addon)
        addon.write_text(yaml.safe_dump({"transformer_consistency": dict(rho=1.0, space_weight=3.5, time_weight=.02, source="fictional"),
                                         "sigma_z_used": SIGMA_Z, "v7_calibration_sha256": cache.file_sha(base)}), encoding="utf-8")
        if ARMS[arm][3] is not None:
            monkeypatch.setenv(checks.MULTIRES_ENV, ARMS[arm][3])
        return condition
    return setup


def _ln(x):
    x = np.asarray(x, dtype=np.float64)
    return (x-x.mean(-1, keepdims=True))/np.sqrt(x.var(-1, keepdims=True)+EPS)


def _d(p, y):
    return float(np.abs(_ln(p)-_ln(y)).mean())


def wake(model, seed=20261216):
    """Deterministic perturbation of every trainable parameter (in place). A freshly built Transformer predicts exactly
    its input (zero-initialised read-out), which would make every shift 0 and the test vacuous."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(.05*torch.randn(p.shape, generator=g, dtype=p.dtype))
    return model


class Recorder(torch.nn.Module):
    """Passes every call through and keeps (controls, prediction)."""
    def __init__(self, inner):
        super().__init__()
        self.inner, self.calls = inner, []

    def forward(self, raw, controls, duration, grid):
        out = self.inner(raw, controls, duration, grid)
        self.calls.append((controls, out.detach().clone()))
        return out


class Blind(torch.nn.Module):
    """The same predictor with every action value replaced by one constant: it cannot respond to the actions."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, raw, controls, duration, grid):
        return self.inner(raw, replace(controls, u_values=torch.zeros_like(controls.u_values)), duration, grid)


def path_ticks(controls):
    """Physical per-cycle actions of a recorded one-window path, expanded by hand: [T, m] float64."""
    n, total = int(controls.n_segments[0]), int(float(controls.duration[0]))
    starts, ends = controls.starts[0, :n].tolist(), controls.ends[0, :n].tolist()
    spec = controls.control_spec
    values = controls.u_values[0, :n].double().numpy()*np.array(spec.scale)+np.array(spec.offset)
    out = np.full((total, values.shape[1]), np.nan)
    for a, b, v in zip(starts, ends, values):
        for tick in range(total):
            if a <= tick+.5 < b:
                out[tick] = v
    assert not np.isnan(out).any() and starts[0] == 0. and ends[-1] == total and starts[1:] == ends[:-1]
    return out


def subset(truth, per_duration=1):
    """A truth with only some windows: per duration the first `per_duration` whose swapped actions differ, and (once,
    where the scene has one: double_well has rest segments, the pendulum's validation windows all differ) the first
    window whose swapped actions equal the executed ones."""
    chosen, same = [], None
    for t in action_check.DURATIONS:
        rows = [w for w in truth["windows"] if w["duration_cycles"] == t]
        chosen += [w for w in rows if w["actions"]["swap"] != w["actions"]["real"]][:per_duration]
        if same is None:
            same = next((w for w in rows if w["actions"]["swap"] == w["actions"]["real"]), None)
    assert len(chosen) == per_duration*len(action_check.DURATIONS) and (same is None) == (truth["system"] == "pendulum")
    return dict(truth, windows=[*chosen, *([] if same is None else [same])])


# ---------------------------------------------------------------- data: per-trajectory parameters

def _double_well_rk4(q, actions, p):
    """dx = a1 x - a3 x^3 - c y + tilt + drive u_x, dy = -k_y y - c x + drive u_y (plus the soft wall beyond |q| = 2.3),
    RK4 with 128 steps per control cycle of 0.25 s."""
    def f(q, u):
        x, y = q
        field = np.array([p["a1"]*x-p["a3"]*x**3-p["coupling"]*y+p["tilt"]+p["drive"]*u[0], -p["k_y"]*y-p["coupling"]*x+p["drive"]*u[1]])
        return field-20.*np.sign(q)*np.maximum(np.abs(q)-2.3, 0.)
    q = np.asarray(q, dtype=np.float64).copy(); h = .25/128
    for u in np.asarray(actions, dtype=np.float64):
        for _ in range(128):
            k1 = f(q, u); k2 = f(q+h*k1/2, u); k3 = f(q+h*k2/2, u); k4 = f(q+h*k3, u)
            q = q+h*(k1+2*k2+2*k3+k4)/6
    return q


def test_truth_uses_each_trajectorys_own_parameters(stage1_data, active):
    """double_well, prand=train: every end state of the truth is the RK4 of the field with the WINDOW trajectory's drawn
    parameters (not the donor's, not the defaults), from the window's true start state, under that mode's actions."""
    active(SPECS["double_well"])
    truth = json.loads(stage1_data["double_well"]["truth"].read_text())
    assert truth["dataset"] == SPECS["double_well"].tag == "double_well~encoder=vjepa21,prand=train-40" and truth["split"] == "validation"
    assert [(w["trajectory_id"], w["start_tick"], w["duration_cycles"]) for w in truth["windows"]] == \
        [(tid, s, t) for tid in VAL_IDS for s in (0, 5, 10, 15, 20) for t in (1., 2., 4., 8.)]
    assert {w["trajectory_id"]: w["donor_id"] for w in truth["windows"]} == {32: 33, 33: 34, 34: 35, 35: 32}
    default = {name: variants.PARAMS["double_well"][name][0] for name in variants.PRAND["double_well"]}
    moved = other = 0
    for w in truth["windows"][::3]:
        tid, t = w["trajectory_id"], int(w["duration_cycles"])
        own = variants.prand_draw("double_well", "train", tid)
        assert set(own) == set(variants.PRAND["double_well"]) and own != variants.prand_draw("double_well", "train", w["donor_id"])
        start = np.asarray(w["y_start"])/48.
        for mode in action_check.CHECK_MODES:
            np.testing.assert_allclose(w["y"][mode], _double_well_rk4(start, w["actions"][mode], own)*48., atol=2e-6)
        if w["actions"]["swap"] != w["actions"]["real"]:
            moved += 1
            wrong = [_double_well_rk4(start, w["actions"]["swap"], p)*48.
                     for p in (default, variants.prand_draw("double_well", "train", w["donor_id"]))]
            other += all(np.linalg.norm(x-np.asarray(w["y"]["swap"])) > 1e-3 for x in wrong)
    assert moved >= 10 and other >= moved-2           # the defaults or the donor's parameters give another end state


def test_truth_of_the_pair_scene(stage1_data, active, monkeypatch):
    """pendulum, tubelet=pair, prand=train: positions only (2 px coordinates), start and real end are the trajectory's own
    states, and the swapped end state follows the window trajectory's drawn `drive` (4 drive u along the tangent)."""
    active(SPECS["pendulum"])
    truth = json.loads(stage1_data["pendulum"]["truth"].read_text())
    assert truth["dataset"] == "pendulum~encoder=vjepa21,prand=train,tubelet=pair-40" and truth["tubelet"] == "pair" and truth["units"] == "px"
    system, v = systems.get(), SPECS["pendulum"].knobs
    from po_jepa.runtime import state_readout
    states = {}
    for w in truth["windows"][::7]:
        tid, s, t = w["trajectory_id"], w["start_tick"], int(w["duration_cycles"])
        if tid not in states:
            states[tid] = system.frames(tid)[0]
        assert np.shape(w["y"]["real"]) == (2,)
        np.testing.assert_allclose(w["y_start"], state_readout.target("pendulum", states[tid][s], {}), atol=0)
        np.testing.assert_allclose(w["y"]["real"], state_readout.target("pendulum", states[tid][s+t], {}), atol=0)
    w = next(w for w in truth["windows"] if w["duration_cycles"] == 4. and w["actions"]["swap"] != w["actions"]["real"])
    tid, s = w["trajectory_id"], w["start_tick"]
    full = system.variant_trajectory(tid, v)
    swapped = systems.splice_window(systems.commanded_controls(tid), systems.commanded_controls(w["donor_id"]), s, 4)
    ends = {}
    own = variants.prand_draw("pendulum", "train", tid)
    assert own["drive"] != variants.PARAMS["pendulum"]["drive"][0] and own == variants.trajectory_params("pendulum", v, tid)
    draw = variants.prand_draw
    for label, scale in (("own", 1.), ("other_drive", 1.25)):
        # the simulator resolves the trajectory's parameters through variants._prand; scale this trajectory's drive there
        # the stub passes the DSET3 schedule argument through (callers give it positionally)
        monkeypatch.setattr(variants, "_prand", lambda system, mode, i, schedule=None, _f=variants._prand, _s=scale: (
            (lambda d, meta: (dict(d, drive=_s*d["drive"]) if i == tid else d, meta))(*_f(system, mode, i, schedule))))
        path = system.variant_trajectory(tid, v, controls=swapped, start=s, state=full[s], ticks=4)
        monkeypatch.undo()
        active(SPECS["pendulum"])
        ends[label] = state_readout.target("pendulum", system.hidden(path[-1][None])[0], {})
    assert draw is variants.prand_draw
    np.testing.assert_allclose(w["y"]["swap"], ends["own"], atol=1e-9)
    assert np.linalg.norm(ends["other_drive"]-ends["own"]) > 1e-3


# ---------------------------------------------------------------- arms

@pytest.mark.parametrize("scene,arm", CASES)
def test_every_stage1_arm(scene, arm, stage1_data, stage1, real21, monkeypatch):
    condition = stage1(scene, arm)
    tool = _tool("action_check")
    features = stage1_data[scene]["features"]
    truth = subset(json.loads(stage1_data[scene]["truth"].read_text()))
    model, loss = comparison.build_condition(condition, CPU)
    assert loss.layer_norm_epsilon == EPS                # the distance of the main score, also for the multi-resolution arm
    expected_class = {"po_jepa_full": "POJEPA", "po_jepa_no_consistency": "POJEPA",
                      "matched_transformer": "TokenTransformer", "transformer_consistency": "TokenTransformer",
                      "jepa_wm_small": "ACPredictor"}[condition]
    assert type(model).__name__ == expected_class
    sampled = []
    if condition == "jepa_wm_small":                     # A6 reads the path per control cycle, not per segment
        original = ac_baseline.tick_actions
        def spy(controls, steps):
            out = original(controls, steps)
            sampled.append(out.clone())
            return out
        monkeypatch.setattr(ac_baseline, "tick_actions", spy)
    recorder = Recorder(wake(model))
    rows = tool.evaluate(recorder, loss, features, "validation", truth, None, CPU)
    modes = action_check.ALL_MODES
    count = 5 if scene == "double_well" else 4
    assert len(rows) == len(truth["windows"]) == count and len(recorder.calls) == len(rows)*len(modes)
    for i, (row, w) in enumerate(zip(rows, truth["windows"])):
        tid, s, t = w["trajectory_id"], w["start_tick"], int(w["duration_cycles"])
        raw = np.load(features/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
        call = dict(zip(modes, recorder.calls[i*len(modes):(i+1)*len(modes)]))
        v = row["values"]
        # what the model was given: the truth's commanded actions; real, swap, zero and negate on identical segments
        first = call["real"][0]
        for mode in action_check.CHECK_MODES:
            controls = call[mode][0]
            np.testing.assert_allclose(path_ticks(controls), w["actions"][mode], atol=1e-6)
            for name in ("starts", "ends", "n_segments", "segment_valid", "duration", "source_origin_seconds"):
                assert torch.equal(getattr(controls, name), getattr(first, name)), (mode, name)
            assert controls.u_values.shape == first.u_values.shape and controls.control_spec == first.control_spec
        assert float(call["main"][0].duration[0]) == float(call["canonical"][0].duration[0]) == t
        np.testing.assert_allclose(path_ticks(call["main"][0]), w["actions"]["real"], atol=1e-6)
        if sampled:
            mine = sampled[i*len(modes):(i+1)*len(modes)]
            assert all(x.shape == mine[0].shape == (1, t, 2) for x in mine)
            assert torch.equal(mine[0], mine[4]) and torch.equal(mine[0], mine[5])       # real = main = canonical per cycle
        # every value from the recorded predictions, with numpy
        target = raw[s+t]
        assert v["identity"] == pytest.approx(_d(raw[s], target), rel=2e-5)
        for mode in modes:
            assert v[f"error:{mode}"] == pytest.approx(_d(call[mode][1][0].numpy(), target), rel=5e-5), mode
            if mode != "real":
                assert v[f"shift:{mode}"] == pytest.approx(_d(call[mode][1][0].numpy(), call["real"][1][0].numpy()), rel=5e-4, abs=1e-9), mode
        same = w["actions"]["swap"] == w["actions"]["real"]
        assert row["identical"]["swap"] is same and (v["shift:swap"] == 0.) is same      # responds iff the actions differ
        assert same or v["shift:swap"] > 1e-6
    # r_col by hand: sum of shift:swap over sum of identity, over the windows whose swapped actions differ
    moved = [r["values"] for r in rows if not r["identical"]["swap"]]
    assert len(moved) == 4
    summary = action_check.report_groups(rows)
    r_col = sum(x["shift:swap"] for x in moved)/sum(x["identity"] for x in moved)
    assert summary["overall"]["relative_shift:swap"] == pytest.approx(r_col, rel=1e-12) and r_col > 1e-6
    assert summary["overall"]["moved:swap"] == 4 and summary["overall"]["windows"] == count
    for t in action_check.DURATIONS:
        one = [r["values"] for r in rows if r["duration_cycles"] == t and not r["identical"]["swap"]]
        assert summary["by_duration"][f"{t:g}"]["relative_shift:swap"] == pytest.approx(one[0]["shift:swap"]/one[0]["identity"], rel=1e-12)
    for mode in ("zero", "negate"):
        assert summary["overall"][f"relative_shift:{mode}"] is not None


@pytest.mark.parametrize("scene,arm", [("double_well", "A1"), ("pendulum", "A3"), ("double_well", "A6")])
def test_a_blind_predictor_reads_exactly_zero(scene, arm, stage1_data, stage1, real21):
    """The same arm with its action values blanked: every shift is exactly 0, r_col = 0 (below the 0.01 of 8.2.1)."""
    condition = stage1(scene, arm)
    tool = _tool("action_check")
    truth = subset(json.loads(stage1_data[scene]["truth"].read_text()))
    model, loss = comparison.build_condition(condition, CPU)
    rows = tool.evaluate(Blind(wake(model)), loss, stage1_data[scene]["features"], "validation", truth, None, CPU)
    assert all(r["values"][f"shift:{m}"] == 0. for r in rows for m in action_check.CHECK_ALTERNATIVES)
    summary = action_check.report_groups(rows)
    assert summary["overall"]["relative_shift:swap"] == 0. and summary["screen"]["flag"] == "no_shift"
    assert all(s["relative_shift:swap"] == 0. for s in summary["by_duration"].values())


# ---------------------------------------------------------------- jobs: the variant comes back from job.json

class Linear(torch.nn.Module):
    """P = z + gain * (integral of u over the window) on two channels: cheap, responds to the actions."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([.5]))

    def forward(self, raw, controls, duration, grid):
        n = int(controls.n_segments[0])
        integral = ((controls.ends[0, :n]-controls.starts[0, :n]).double()[:, None]*controls.u_values[0, :n].double()).sum(0)
        out = raw.double().clone()
        out[..., 2] += .5*float(integral[0]); out[..., 3] += .5*float(integral[1])
        return out.float()


def _job(root, scene, condition, variant, **extra):
    job = root/"job"/"run"/"job"; job.mkdir(parents=True)
    record = dict(seed=1703, updates=20000, dataset=SPECS[scene].tag, condition=condition, **extra)
    if variant != checks.V7_VARIANT_DEFAULT:
        record["variant"] = variant
    (job/"job.json").write_text(json.dumps(record))
    return root/"job", job


OLD_KEYS = {"kind", "dataset", "split", "limit", "units", "job_dir", "condition", "seed", "updates", "variant", "best",
            "registration_sha256", "truth_sha256", "probe", "readout_note", "action_alignment", "negate_bounds", "overall",
            "by_duration", "screen", "screen_by_duration", "evaluation_check", "rows", "device", "seconds",
            "scientific_conclusions_verified"}


@pytest.mark.parametrize("scene,arm", CASES)
def test_run_rebuilds_the_arms_variant_from_job_json(scene, arm, stage1_data, stage1, real21, tmp_path, monkeypatch):
    """`run --job` with nothing but job.json: the loader is called under exactly the variant the training recorded
    (v7jobs.with_variant), on the Stage 1 dataset, and the report is the ordinary one plus status = ok."""
    condition = stage1(scene, arm)
    variant = dict(checks.v7_variant())
    assert variant.get("scale") == TIER and variant.get("structure") == ARMS[arm][1] and variant.get("space_structure") == ARMS[arm][2]
    assert variant.get("multires_jepa") == ARMS[arm][3]
    job_root, job = _job(tmp_path, scene, condition, variant)
    (job/"training"/condition).mkdir(parents=True); (job/"training"/condition/"COMPLETE.json").write_text("{}")
    seen = {}

    def loader(got, training_run, device):
        seen.update(condition=got, variant=dict(checks.v7_variant()), dataset=datasets.active().tag, run=training_run,
                    encoder=encoders.name_of())
        return Linear(), comparison.build_condition("identity", "cpu")[1], dict(step=3, checkpoint_sha256="cd"*32), dict(fake=True)
    monkeypatch.setattr(v7jobs, "load_for_evaluation", loader)
    main_structure(monkeypatch)                           # the caller's environment carries none of the arm's switches
    for name in (checks.STRUCTURE_ENV, checks.SPACE_STRUCTURE_ENV, checks.MULTIRES_ENV, checks.SCALE_ENV, checks.PARTITION_ENV,
                 checks.COMPLEMENT_ENV, checks.READOUT_INVERSE_ENV, checks.BOUNDED_EXPANSION_ENV):
        os.environ.pop(name, None)
    tool = _tool("action_check")
    out = tmp_path/"report.json"
    assert tool.main(["run", "--job", str(job_root), "--features", str(stage1_data[scene]["features"]), "--split", "validation",
                      "--truth", str(stage1_data[scene]["truth"]), "--output", str(out), "--device", "cpu"]) == 0
    assert seen == dict(condition=condition, variant=variant, dataset=SPECS[scene].tag, run=job.resolve(), encoder="vjepa21")
    r = json.loads(out.read_text())
    assert set(r) == OLD_KEYS | {"status", "delivery_manifest_sha256"} and r["status"] == "ok" and r["kind"] == "action_check"
    assert r["delivery_manifest_sha256"] == MANIFEST_SHA()
    assert (r["dataset"], r["split"], r["condition"], r["seed"], r["updates"], r["variant"]) == \
        (SPECS[scene].tag, "validation", condition, 1703, 20000, variant)
    assert len(r["rows"]) == 80 and r["overall"] == action_check.summarize(r["rows"]) and r["evaluation_check"] is None
    moved = [x["values"] for x in r["rows"] if not x["identical"]["swap"]]
    assert r["overall"]["relative_shift:swap"] == pytest.approx(sum(x["shift:swap"] for x in moved)/sum(x["identity"] for x in moved), rel=1e-12)
    assert len(moved) == (65 if scene == "double_well" else 80) and r["overall"]["relative_shift:swap"] > 0 and set(r["by_duration"]) == {"1", "2", "4", "8"}


# ---------------------------------------------------------------- status: diverged, unfinished, failed otherwise

NONFINITE = dict(condition="matched_transformer", completed_updates=412, attempted_update=413, query_sequence_sha256="ab"*32,
                 best=dict(step=400), error_type="ValueError", error="nonfinite JEPA loss", retry_performed=False,
                 failed_step_may_have_modified_optimizer=True, spectral_fallbacks=None)
TOO_WEAK = dict(NONFINITE, condition="transformer_consistency", error_type="ConsistencyTooWeak", completed_updates=2000,
                attempted_update=2000, error="一致性太弱：第 2000 步时加权一致性梯度占 JEPA 梯度的中位数为 0.001")
# finiteness stops of one training update (losses, gradients, parameters, the model's own forward) and of the validation,
# as the sources word them (file under src/po_jepa, message)
FINITENESS_STOPS = (("runtime/comparison.py", "nonfinite JEPA loss"), ("runtime/comparison.py", "nonfinite multi-resolution total loss"),
                    ("runtime/comparison.py", "required Transformer gradient nonfinite"),
                    ("runtime/comparison.py", "updated Transformer parameter nonfinite"),
                    ("runtime/comparison.py", "nonfinite validation future distance"),
                    ("runtime/training.py", "all six training losses must be finite before backward"),
                    ("runtime/training.py", "required predictor gradient nonfinite"),
                    ("runtime/ac_training.py", "AC gradient nonfinite"), ("runtime/addon/conditions.py", "gradient nonfinite"),
                    ("runtime/training.py", "updated parameter is nonfinite; stop without rollback"),
                    ("runtime/training.py", "AdamW state contains nonfinite values; stop without rollback"),
                    ("losses.py", "total loss must remain finite float64"),
                    ("losses.py", "temporal raw float32 difference must remain finite"),
                    ("losses.py", "partition raw float32 difference must remain finite"),
                    ("losses.py", "spatial raw float32 difference must remain finite"),
                    ("losses.py", "spatial reference change energy must be finite"),
                    ("runtime/training.py", "weighted multi-resolution JEPA term must be finite"),
                    ("generic_consistency.py", "temporal raw float32 difference must remain finite"),
                    ("generic_consistency.py", "spatial raw float32 difference must remain finite"),
                    ("dynamics.py", "propagated coefficients must be finite"), ("dynamics.py", "bounded maps must be finite"),
                    ("dynamics.py", "float64 damping and angle products must be finite"),
                    ("model.py", "painter readout must be finite"),
                    # ACTS1 (Codex ACTS1 P1): the producers now say "nonfinite" where a value is non-finite
                    ("runtime/comparison.py", "nonfinite condition update diagnostics (gradient maximum or loss value)"),
                    ("runtime/comparison.py", "nonfinite AC update diagnostics (gradient maximum)"),
                    ("runtime/addon/conditions.py", "nonfinite condition update diagnostics (gradient maximum or loss value)"),
                    ("runtime/painter_only.py", "nonfinite condition update diagnostics (gradient maximum or loss value)"),
                    ("losses.py", "weighted positive loss is nonfinite in float64 (overflow)"),
                    ("model.py", "is nonfinite ("), ("model.py", "readout inverse basis QR is nonfinite"))
# finite-but-structural failures of the same steps: never a divergence (Codex ACTS1 P1)
STRUCTURAL_STOPS = (("runtime/comparison.py", "condition update count/readouts/loss names mismatch"),
                    ("runtime/comparison.py", "AC update count mismatch"),
                    ("runtime/addon/conditions.py", "condition update count/readouts/loss names mismatch"),
                    ("runtime/painter_only.py", "condition update count/readouts/loss names mismatch"),
                    ("losses.py", "weighted positive loss is not representable in float64 (underflow)"),
                    ("model.py", "readout inverse basis must have full column rank"),
                    # ACTS1-fix2 (Codex ACTS1-fix1 P1): a missing gradient and a finite negative distance
                    ("runtime/training.py", "required predictor gradient missing"),
                    ("runtime/comparison.py", "required Transformer gradient missing"),
                    ("runtime/ac_training.py", "AC gradient missing"), ("runtime/addon/conditions.py", "gradient missing"),
                    ("runtime/comparison.py", "negative validation future distance"))


def test_diverged_reads_the_failure_record_alone():
    tool = _tool("action_check")
    assert tool.diverged(NONFINITE)
    for path, message in FINITENESS_STOPS:
        assert message in (ROOT/"src/po_jepa"/path).read_text(), message           # the sources still say it this way
        assert tool.diverged(dict(NONFINITE, error=message)), message
    for path, message in STRUCTURAL_STOPS:
        assert message in (ROOT/"src/po_jepa"/path).read_text(), message
        assert not tool.diverged(dict(NONFINITE, error=message)) and tool.failure_status(dict(NONFINITE, error=message)) is None
    for path in ("runtime/comparison.py", "runtime/addon/conditions.py", "runtime/painter_only.py"):
        assert "finite diagnostics mismatch" not in (ROOT/"src/po_jepa"/path).read_text(), path
    for other in (dict(NONFINITE, error_type="OutOfMemoryError", error="CUDA out of memory. Tried to allocate 2.00 GiB"),
                  dict(NONFINITE, error_type="RuntimeError", error="nonfinite JEPA loss"),
                  dict(NONFINITE, error_type="FileNotFoundError", error="checkpoint missing"),
                  dict(NONFINITE, error="training cache changed during the run"),
                  dict(NONFINITE, completed_updates=0), dict(NONFINITE, completed_updates=None), dict(NONFINITE, completed_updates=True),
                  dict(NONFINITE, completed_updates=0, attempted_update=1),   # the very first update: set-up, not divergence
                  dict(NONFINITE, error=None), {k: v for k, v in NONFINITE.items() if k != "error"}, None, "nonfinite", {}):
        assert not tool.diverged(other) and tool.failure_status(other) is None, other
    assert tool.diverged(dict(NONFINITE, completed_updates=1, attempted_update=2)) and tool.failure_status(NONFINITE) == "training_diverged"
    assert not tool.diverged(TOO_WEAK) and tool.failure_status(TOO_WEAK) == "training_stopped_consistency_too_weak"
    assert comparison.ConsistencyTooWeak.__name__ == tool.TOO_WEAK_ERROR_TYPE and issubclass(comparison.ConsistencyTooWeak, ValueError)
    text = (ROOT/"src/po_jepa/runtime/comparison.py").read_text()                  # the failure record is written with these keys
    assert "error_type=type(error).__name__,error=str(error)" in text and "completed_updates=completed" in text


def _status_args(job_root, stage1_data, out, scene="double_well"):
    return ["run", "--job", str(job_root), "--features", str(stage1_data[scene]["features"]), "--split", "validation",
            "--truth", str(stage1_data[scene]["truth"]), "--output", str(out), "--device", "cpu"]


def _registered(job):
    """the preregistration.json a training job holds (run_job writes it before training starts)"""
    (job/"preregistration.json").write_text(json.dumps(v7jobs.evaluation_registration()))


def _no_loader(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("no checkpoint may be read")
    monkeypatch.setattr(v7jobs, "load_for_evaluation", refuse)


@pytest.mark.parametrize("arm,record,status", [("A3", NONFINITE, "training_diverged"),
                                               ("A4", TOO_WEAK, "training_stopped_consistency_too_weak")])
def test_a_stopped_training_gets_a_status_report(arm, record, status, stage1_data, stage1, real21, tmp_path, monkeypatch, capsys):
    condition = stage1("double_well", arm)
    variant = dict(checks.v7_variant())
    job_root, job = _job(tmp_path, "double_well", condition, variant)
    root = job.resolve()/"training"/condition; root.mkdir(parents=True)
    (root/"FAILED.json").write_text(json.dumps(record))
    _registered(job)
    _no_loader(monkeypatch)
    tool = _tool("action_check")
    out = tmp_path/"report.json"
    assert tool.main(_status_args(job_root, stage1_data, out)) == 0
    r = json.loads(out.read_text())
    assert r == dict(kind="action_check", status=status, dataset="double_well~encoder=vjepa21,prand=train-40",
                     split="validation", limit=None, job_dir=str(job.resolve()), condition=condition, seed=1703, updates=20000,
                     variant=variant, delivery_manifest_sha256=MANIFEST_SHA(), best=None, overall=None, by_duration=None, screen=None, screen_by_duration=None, rows=[],
                     failure=dict(error_type=record["error_type"], error=record["error"], completed_updates=record["completed_updates"],
                                  attempted_update=record["attempted_update"], file=str(root/"FAILED.json"),
                                  sha256=hashlib.sha256((root/"FAILED.json").read_bytes()).hexdigest()),
                     note=r["note"], scientific_conclusions_verified=False)
    assert "no other checkpoint is read" in r["note"] and status in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists"):                              # never overwritten
        tool.main(_status_args(job_root, stage1_data, out))


@pytest.mark.parametrize("record,code,word", [
    (dict(NONFINITE, error_type="OutOfMemoryError", error="CUDA out of memory"), 4, "neither a divergence"),
    (dict(NONFINITE, completed_updates=0, attempted_update=1), 4, "neither a divergence"),
    (None, 3, "not finished")])
def test_other_training_states_write_nothing(record, code, word, stage1_data, stage1, real21, tmp_path, monkeypatch, capsys):
    condition = stage1("double_well", "A3")
    job_root, job = _job(tmp_path, "double_well", condition, dict(checks.v7_variant()))
    root = job/"training"/condition; root.mkdir(parents=True)
    if record is not None:
        (root/"FAILED.json").write_text(json.dumps(record))
        _registered(job)
    _no_loader(monkeypatch)
    tool = _tool("action_check")
    out = tmp_path/"report.json"
    with pytest.raises(SystemExit) as stop:
        tool.main(_status_args(job_root, stage1_data, out))
    assert stop.value.code == code == (tool.EXIT_FAILED_OTHER if record else tool.EXIT_UNFINISHED)
    assert word in capsys.readouterr().err and not out.exists() and not list(tmp_path.glob("*.partial"))


def MANIFEST_SHA():
    """what every written report must carry: the digest of MANIFEST.json, every listed file checked against it"""
    return hashlib.sha256((Path(workflow.ROOT)/"MANIFEST.json").read_bytes()).hexdigest()


@pytest.mark.parametrize("state", ["complete", "diverged"])
def test_a_changed_source_writes_nothing(state, stage1_data, stage1, real21, tmp_path, monkeypatch):
    """the delivery check comes before anything is read: a source file that differs from MANIFEST.json stops the run"""
    condition = stage1("double_well", "A3")
    job_root, job = _job(tmp_path, "double_well", condition, dict(checks.v7_variant()))
    root = job/"training"/condition; root.mkdir(parents=True)
    (root/("COMPLETE.json" if state == "complete" else "FAILED.json")).write_text("{}" if state == "complete" else json.dumps(NONFINITE))
    _no_loader(monkeypatch)

    def changed():
        raise ValueError("delivery source changed: tools/action_check.py")
    monkeypatch.setattr(workflow, "verify_bundle", changed)
    out = tmp_path/"report.json"
    with pytest.raises(SystemExit, match="delivery check failed .*tools/action_check.py.*nothing written"):
        _tool("action_check").main(_status_args(job_root, stage1_data, out))
    assert not out.exists()


def _record(error):
    """the FAILED.json record run_prepared_condition writes for this error after 412 completed updates"""
    return dict(NONFINITE, error_type=type(error).__name__, error=str(error))


def test_the_producers_say_what_failed():
    """real errors, raised by the real code (Codex ACTS1 P1): a float64 overflow of a weighted loss and a NaN in the
    read-in/read-out pair are divergences; a finite readout-count mismatch of a training update is not"""
    from po_jepa import losses
    from test_inv_readout_inverse import make_model
    from test_addon_conditions import case
    from po_jepa.runtime.addon import conditions
    import po_jepa.model as model_module
    tool = _tool("action_check")
    config = losses.LossConfig(jepa_exponent=1., layer_norm_epsilon=1e-5, time_epsilon=1e-8, space_epsilon=1e-8, time_weight=10.,
                               space_weight=.25, consistency_metric="input_scale", temporal_partition="dyadic")
    def reduced(value, dtype):
        return losses.ReducedLoss(torch.full((2,), value, dtype=dtype), torch.tensor(value, dtype=dtype))
    with pytest.raises(ValueError) as overflow:
        losses.weighted_total_loss(reduced(1., torch.float32), reduced(1e308, torch.float64), reduced(1., torch.float64), config=config)
    assert "nonfinite" in str(overflow.value) and tool.failure_status(_record(overflow.value)) == "training_diverged"
    with pytest.raises(ValueError) as underflow:
        losses.weighted_total_loss(reduced(1., torch.float32), reduced(1e-320, torch.float64), reduced(1., torch.float64),
                                   config=config, consistency_scale=1e-10)
    assert "underflow" in str(underflow.value) and tool.failure_status(_record(underflow.value)) is None
    model = make_model("b")
    with torch.no_grad():
        model.p_in.basis.fill_(float("nan"))
    with pytest.raises(ValueError) as nan:
        model_module.require_readout_inverse(model)
    assert "nonfinite" in str(nan.value) and tool.failure_status(_record(nan.value)) == "training_diverged"
    model = make_model("b")
    original = model_module.readout_identity_defect
    try:                                                       # a NaN defect of finite parameters (float32 composition)
        model_module.readout_identity_defect = lambda model: float("nan")
        with pytest.raises(ValueError) as nan:
            model_module.require_readout_inverse(model)
        model_module.readout_identity_defect = lambda model: 1.
        with pytest.raises(ValueError) as lost:
            model_module.require_readout_inverse(model)
    finally:
        model_module.readout_identity_defect = original
    assert model_module.INVERSE_LOST_MARK in str(nan.value) and tool.failure_status(_record(nan.value)) == "training_diverged"
    assert model_module.INVERSE_LOST_MARK in str(lost.value) and tool.failure_status(_record(lost.value)) is None
    with torch.no_grad():
        model.p_in.basis.zero_()
    with pytest.raises(ValueError, match="full column rank") as rank:
        model_module.require_readout_inverse(model)
    assert tool.failure_status(_record(rank.value)) is None
    model, batch, loss_config = case("koopman")
    optimizer = comparison.make_optimizer(model)
    model.train()
    original = conditions.expected_readouts
    try:
        conditions.expected_readouts = lambda condition, model, **_: 3
        with pytest.raises(ValueError) as structural:
            comparison._observed_update("koopman", model, optimizer, batch, loss_config, 0)
    finally:
        conditions.expected_readouts = original
    assert str(structural.value) == "condition update count/readouts/loss names mismatch"
    assert tool.failure_status(_record(structural.value)) is None
    # a missing gradient is no divergence, a NaN gradient is (Codex ACTS1-fix1 P1)
    parameters = list(model.named_parameters())
    for p in model.parameters():
        p.grad = None
    with pytest.raises(ValueError) as missing:
        conditions._finish(parameters, optimizer, loss_config, 0, {}, "Koopman")
    for p in model.parameters():
        p.grad = torch.full_like(p, float("nan"))
    with pytest.raises(ValueError) as nan_grad:
        conditions._finish(parameters, optimizer, loss_config, 0, {}, "Koopman")
    assert str(missing.value) == "required Koopman gradient missing" and tool.failure_status(_record(missing.value)) is None
    assert str(nan_grad.value) == "required Koopman gradient nonfinite"
    assert tool.failure_status(_record(nan_grad.value)) == "training_diverged"
    assert tool.failure_status(_record(ValueError("negative validation future distance"))) is None


_NONFINITE_CALLS = ("isnan", "isinf", "_nonfinite_real")


def _finite_worded_range_guards(source):
    """(line, message) of every `raise ValueError(...)` whose message (any branch of a conditional message) mentions
    "finite", that is reached through an `if` test comparing a value with a bound, and where no guard that holds at the
    raise (an enclosing `if` test, its negation for an `else` branch, or the condition of a conditional message)
    implies on its own that some value is non-finite. Follows nested ifs, else branches, conditional messages
    (x if c else y), and names assigned in the same function (valid = ...; if not valid). Comparisons of shapes, ranks,
    lengths or types are structural, not value bounds."""
    import ast
    import copy
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    cache = {}

    def scope_of(node):
        while node is not None and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            node = parents.get(node)
        return node

    def assignments(scope):
        if id(scope) not in cache:
            found = cache[id(scope)] = {}
            for n in ast.walk(scope):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            found.setdefault(t.id, []).append(n.value)
                elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name) and n.value is not None:
                    found.setdefault(n.target.id, []).append(n.value)
        return cache[id(scope)]

    def expand(test, names, depth=0):
        """the test with local names replaced by the expressions assigned to them (several assignments joined by `or`)"""
        if depth > 2:
            return test

        class Inline(ast.NodeTransformer):
            def visit_Name(self, n):
                if n.id in names and isinstance(n.ctx, ast.Load):
                    values = [expand(v, names, depth+1) for v in names[n.id]]
                    return values[0] if len(values) == 1 else ast.BoolOp(op=ast.Or(), values=values)
                return n
        return Inline().visit(copy.deepcopy(test))

    def structural(node):
        """an operand built only from shapes, ranks, lengths, types and constants (Codex ACTS1-fix4 P2: a value compared
        with a length, or a value divided by numel(), is a value bound)"""
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, ast.Attribute):
            return node.attr in ("shape", "ndim", "size")     # numpy .size is an element count
        if isinstance(node, ast.Subscript):
            return structural(node.value) and structural(node.slice)
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(structural(e) for e in node.elts)
        if isinstance(node, ast.BinOp):
            return structural(node.left) and structural(node.right)
        if isinstance(node, ast.UnaryOp):
            return structural(node.operand)
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", "")
            if name in ("len", "type", "isinstance"):
                return True
            if name in ("min", "max") and len(node.args) == 1 and not node.keywords:
                return structural(node.args[0])
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("dim", "numel", "size") and not node.args:
                return True
        return False

    def ranged(test):
        for n in ast.walk(test):
            if isinstance(n, ast.Compare) and not all(structural(c) for c in [n.left, *n.comparators]):
                if any(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for o in n.ops):
                    return True
                if (any(isinstance(o, (ast.Eq, ast.NotEq)) for o in n.ops)
                        and any(isinstance(c, ast.Constant) and type(c.value) in (int, float) for c in [n.left, *n.comparators])):
                    return True
        return False

    def call_name(call):
        f = call.func
        return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")

    def finite_atom(test):
        """True if `test` (unnegated) implies a value is finite: isfinite(x), isfinite(x).all()"""
        if isinstance(test, ast.Call):
            name = call_name(test)
            if name == "isfinite":
                return True
            if isinstance(test.func, ast.Attribute) and name == "all" and isinstance(test.func.value, ast.Call):
                return finite_atom(test.func.value)
            if name == "all" and test.args:
                return finite_atom(test.args[0])
        if isinstance(test, (ast.GeneratorExp, ast.ListComp)):
            return finite_atom(test.elt)
        return False

    def implies_nonfinite(test):
        """True if `test` holding implies on its own that some value is non-finite"""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return finite_atom(test.operand)
        if isinstance(test, ast.BoolOp):
            parts = [implies_nonfinite(v) for v in test.values]
            return all(parts) if isinstance(test.op, ast.Or) else any(parts)
        if isinstance(test, ast.Call):
            name = call_name(test)
            if name in _NONFINITE_CALLS:
                return True
            if name == "any" and test.args:          # all(...) is no evidence: all([]) is True (Codex ACTS1-fix4 P2)
                return implies_nonfinite(test.args[0])
            if isinstance(test.func, ast.Attribute) and name == "any" and isinstance(test.func.value, ast.Call):
                return implies_nonfinite(test.func.value)
        if isinstance(test, (ast.GeneratorExp, ast.ListComp)):
            return implies_nonfinite(test.elt)
        return False

    def branches(node, guards=()):
        """(text, guards of that text) of every branch of a message expression"""
        if isinstance(node, ast.IfExp):
            return (branches(node.body, guards+(node.test,))
                    + branches(node.orelse, guards+(ast.UnaryOp(op=ast.Not(), operand=node.test),)))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [(node.value, guards)]
        if isinstance(node, ast.JoinedStr):
            return [("".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values), guards)]
        if isinstance(node, ast.BinOp):
            return [(a+b, ga+gb) for a, ga in branches(node.left, guards) for b, gb in branches(node.right, ())]
        return [("", guards)]

    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and getattr(node.exc.func, "id", "") == "ValueError"
                and node.exc.args):
            continue
        names = assignments(scope_of(node))
        tests, child, p = [], node, parents.get(node)
        while p is not None and not isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            if isinstance(p, ast.If):
                tests.append(p.test if child in p.body else ast.UnaryOp(op=ast.Not(), operand=p.test))
            child, p = p, parents.get(p)
        tests = [expand(t, names) for t in tests]
        if not any(ranged(t) for t in tests):
            continue
        for message, inner in branches(node.exc.args[0]):
            if "finite" not in message.lower():
                continue
            if any(implies_nonfinite(g) for g in tests+[expand(g, names) for g in inner]):
                continue
            found.append((node.lineno, message))
    return found



_SCANNER_CALIBRATION = {
    # flagged: a finite out-of-range value reaches a "finite" message
    "combined": ('def g(x):\n    if not math.isfinite(x) or x <= 0:\n        raise ValueError("x must be finite and positive")\n', 1),
    "nested": ('def g(x):\n    if not math.isfinite(x) or x <= 0:\n        if True:\n            raise ValueError("x must be finite and positive")\n', 1),
    "ifexp": ('def g(x):\n    if not math.isfinite(x) or x <= 0:\n        raise ValueError("x must be finite" if x else "x bad")\n', 1),
    "valid": ('def g(x):\n    valid = math.isfinite(x) and x > 0\n    if not valid:\n        raise ValueError("x must be finite and positive")\n', 1),
    "else": ('def g(x):\n    if math.isfinite(x) and x > 0:\n        pass\n    else:\n        raise ValueError("x must be finite and positive")\n', 1),
    "positive_isfinite": ('def g(x):\n    if x > 0 or math.isfinite(x):\n        raise ValueError("x must be finite")\n', 1),
    # Codex ACTS1-fix4 P2: a value bound that mentions a length, a numel() ratio, a field of a local dict that also
    # holds a length, and all() over a possibly empty collection
    "len_bound": ('def g(x, xs):\n    if not math.isfinite(x) or x <= len(xs):\n        raise ValueError("x must be finite and above length")\n', 1),
    "numel_ratio": ('def g(x):\n    if not torch.isfinite(x).all() or x.sum()/x.numel() <= 0:\n        raise ValueError("x must be finite with positive mean")\n', 1),
    "dict_field": ('def g(x, xs):\n    result = dict(value=x, count=len(xs))\n    if result["value"] <= 0:\n        raise ValueError("value must be finite and positive")\n', 1),
    "empty_all": ('def g(x, xs):\n    if all(math.isnan(t) for t in xs):\n        if x <= 0:\n            raise ValueError("x must be finite and positive")\n', 1),
    # not flagged
    "split": ('def g(x):\n    if not math.isfinite(x):\n        raise ValueError("x is nonfinite")\n    if x <= 0:\n        raise ValueError("x must be positive")\n', 0),
    "ok_ifexp": ('def g(x):\n    valid = math.isfinite(x) and x > 0\n    if not valid:\n        raise ValueError("x is nonfinite" if _nonfinite_real(x) else "x must be positive")\n', 0),
    "outer_nonfinite": ('def g(x):\n    if not torch.isfinite(x).all():\n        if x.sum() > 0:\n            raise ValueError("x must be finite")\n', 0),
    "any_gen": ('def g(a, c):\n    if any(not torch.isfinite(t).all() for t in a) or (c is not None and not torch.isfinite(c).all()):\n        if k < n:\n            raise ValueError("values must be finite")\n', 0),
    "struct": ('def g(x):\n    if x.dtype != f32 or min(x.shape) <= 0 or not torch.isfinite(x).all():\n        raise ValueError("x must be finite float32")\n', 0),
    "any_isnan": ('def g(x, xs):\n    if any(math.isnan(t) for t in xs):\n        if x <= 0:\n            raise ValueError("xs must be finite")\n', 0),
    "shape_bound": ('def g(x, n):\n    if x.shape[1] < n.shape[0]*2 or not torch.isfinite(x).all():\n        raise ValueError("x must be finite with enough columns")\n', 0),
}


# Codex ACTS1-fix3 P2: the whole package is scanned, not a hand-picked module list. A flagged site stays only if it
# cannot be raised inside a Stage 1 training update; each one is listed here with the reason.
FINITE_WORDED_EXEMPT = {   # (module or package directory/, message prefix or "" for any) -> reason
    ("ac_baseline.py", "DINO-WM / JEPA-WM take no state token"):
        "ACSpec.__post_init__, config validation when the model is built, before the first update; 'finite' means a bounded context window",
    ("painter_only.py", "{} must be a finite positive float"):
        "PainterOnlySpec.__post_init__ (paint/erase rate init): a frozen config the optimizer never changes, re-checked when a checkpoint is saved; painter-only is not one of the Stage 1 arms A1-A7",
    ("plugin_kernel.py", "sigma_z must be a finite positive number"): "plugin config __post_init__, before the first update",
    ("plugin_kernel.py", "action_norm_bound must be a finite positive float"): "plugin config __post_init__, before the first update",
    ("droid/", ""): "DROID pipeline: not a Stage 1 arm (Stage 1 runs the v7 tasks); its checks are config/calibration/DROID-only",
    ("learning_curve.py", ""): "LC1 learning-curve decision (merged at integration): reads finished runs' validation curves "
                               "offline, imported only by tools/lc_*.py, never on a training path",
    ("physics_exam_v2/", ""): "E1 exam scoring core (merged at integration): scores finished answer sheets offline, imported by no "
                              "training or action-check module, so its errors never reach a training FAILED.json",
}


def test_finite_worded_scanner_calibration():
    """the scanner flags the three patterns Codex ACTS1-fix3 P2 named (guard in an outer if, conditional message,
    guard stored in a local name) plus else branches, and passes split checks and structural guards"""
    for name, (source, expected) in _SCANNER_CALIBRATION.items():
        assert len(_finite_worded_range_guards(source)) == expected, name


def test_split_checks_outside_the_update_modules():
    """ACTS1-fix4: sites the whole-package scan found are split too; a finite out-of-range value no longer says
    "finite" (and is not a divergence), a non-finite value still does"""
    import numpy as np
    from po_jepa import simulation, theory_bounds
    tool = _tool("action_check")
    def message(call):
        with pytest.raises(ValueError) as caught:
            call()
        return str(caught.value)
    finite_bad = [message(lambda: theory_bounds.partition_times((1., 0.))),
                  message(lambda: simulation.rk4_step(np.zeros(2), np.zeros(2), 0.)),
                  message(lambda: simulation.vector_field(np.full(2, 3.), np.zeros(2))),
                  message(lambda: simulation.vector_field(np.zeros(2), np.full(2, .6)))]
    nonfinite = [message(lambda: theory_bounds.partition_times((1., float("inf")))),
                 message(lambda: simulation.rk4_step(np.zeros(2), np.zeros(2), float("nan"))),
                 message(lambda: simulation.vector_field(np.full(2, float("nan")), np.zeros(2)))]
    with pytest.raises(ValueError, match="^partition durations must be positive$"):   # element order kept (Codex ACTS1-fix4 P3)
        theory_bounds.partition_times((0., 10**1000))
    with pytest.raises(OverflowError):
        theory_bounds.partition_times((10**1000, 0.))
    for text in finite_bad:
        assert "finite" not in text.lower(), text
        assert tool.failure_status(_record(ValueError(text))) is None, text
    for text in nonfinite:
        assert "finite" in text.lower() and tool.failure_status(_record(ValueError(text))) == "training_diverged", text


def test_no_finite_worded_error_for_a_degenerate_finite_value():
    """mechanism check (Codex ACTS1-fix2 P1, after the same class came back twice; whole package since ACTS1-fix3 P2):
    outside FINITE_WORDED_EXEMPT, a non-finite value and a finite out-of-range value (zero scale, zero median energy, negative length, out of
    bounds) are reported by separate errors, and only the first says "finite"; structural checks (dtype, shape,
    device) that also say "finite" fail the same way at the first update, so completed_updates >= 1 excludes them"""
    package = ROOT/"src/po_jepa"
    flagged = {}
    for path in sorted(package.rglob("*.py")):
        name = path.relative_to(package).as_posix()
        hits = _finite_worded_range_guards(path.read_text(encoding="utf-8"))
        hits = [(line, message) for line, message in hits
                if not any((name == where or (where.endswith("/") and name.startswith(where))) and message.startswith(prefix)
                           for where, prefix in FINITE_WORDED_EXEMPT)]
        if hits:
            flagged[name] = hits
    assert flagged == {}
    from po_jepa import losses
    tool = _tool("action_check")
    with pytest.raises(ValueError) as constant:                       # a constant input sample: s^2 = 0
        losses.input_scale(torch.ones(2, 4, 3))
    with pytest.raises(ValueError) as nan_input:
        losses.input_scale(torch.tensor([[[0., float("nan")]]]).expand(2, 4, 2).clone())
    assert tool.failure_status(_record(constant.value)) is None
    assert tool.failure_status(_record(nan_input.value)) == "training_diverged"
    energy = losses.spatial_invariant_epsilon
    with pytest.raises(ValueError) as zero_median:                    # more than half the batch without coarse change
        energy(torch.tensor([0., 0., 1.], dtype=torch.float64))
    with pytest.raises(ValueError) as nan_median:
        energy(torch.tensor([float("nan")]*3, dtype=torch.float64))
    assert tool.failure_status(_record(zero_median.value)) is None
    assert tool.failure_status(_record(nan_median.value)) == "training_diverged"


def test_one_resolver_for_the_tool_and_the_loader(tmp_path, monkeypatch):
    """tools/action_check.py and load_for_evaluation (v7jobs._linked_training_root) stop at the same training directory
    and refuse the same links (Codex ACTS1 P1): a FAILED.json stops both, even with a complete training further up."""
    from po_jepa.runtime import workflow
    tool = _tool("action_check")
    condition = "matched_transformer"
    registration = dict(fake="registration")
    monkeypatch.setattr(v7jobs, "evaluation_registration", lambda: dict(registration))
    def job(name, prereg=registration, **extra):
        folder = tmp_path/name; (folder/"training"/condition).mkdir(parents=True)
        record = dict(dict(condition=condition, dataset="double_well-40", seed=1703), **extra)
        (folder/"job.json").write_text(json.dumps(record)); (folder/"preregistration.json").write_text(json.dumps(prereg))
        return folder, record
    def loader(folder, record):
        return v7jobs._linked_training_root(folder, record, condition, registration, workflow.read)
    def mark(folder, *names, remove=()):
        for name in names:
            (folder/"training"/condition/name).write_text("{}")
        for name in remove:
            (folder/"training"/condition/name).unlink()
    old, old_record = job("old")
    new, new_record = job("new", resume_from=str(old))
    eva, eva_record = job("eva", training_run=str(new))
    assert tool.training_state(eva, eva_record, condition) == ("unfinished", old/"training"/condition) and \
        loader(eva, eva_record) == old/"training"/condition                           # unfinished: as before
    mark(old, "FAILED.json")
    assert tool.training_state(eva, eva_record, condition) == ("failed", old/"training"/condition)
    with pytest.raises(ValueError, match="FAILED.json"):
        loader(eva, eva_record)
    mark(new, "COMPLETE.json")                                                       # the resumed job finished
    assert tool.training_state(eva, eva_record, condition) == ("complete", new/"training"/condition) == ("complete", loader(eva, eva_record))
    mark(new, "FAILED.json", remove=["COMPLETE.json"]); mark(old, "COMPLETE.json", remove=["FAILED.json"])
    assert tool.training_state(eva, eva_record, condition) == ("failed", new/"training"/condition)   # this level failed,
    with pytest.raises(ValueError, match="FAILED.json"):                                         # its ancestor complete
        loader(eva, eva_record)
    assert tool.training_state(old, old_record, "identity") == ("complete", None)
    mark(old, "FAILED.json")
    with pytest.raises(SystemExit, match="COMPLETE.json 和 FAILED.json"):
        tool.training_state(old, old_record, condition)
    with pytest.raises(ValueError, match="COMPLETE.json 和 FAILED.json"):
        loader(old, old_record)
    stale, _ = job("stale", prereg=dict(fake="another registration"))                # same condition, other preregistration
    other, _ = job("other"); (other/"job.json").write_text(json.dumps(dict(condition="po_jepa_full")))
    dataset, _ = job("dataset", dataset="another-dataset-2000")                      # Codex ACTS1-fix1 P2: every
    seed, _ = job("seed", seed=9999)                                                 # level's dataset and seed
    unseeded, _ = job("unseeded"); (unseeded/"job.json").write_text(json.dumps(dict(condition=condition, dataset="double_well-40")))
    for target, word in ((tmp_path/"missing", "缺 job.json"), (stale, "预登记"), (other, "另一个条件"),
                         (dataset, "dataset"), (seed, "seed"), (unseeded, "seed")):
        link, link_record = job(f"link-{target.name}", training_run=str(target))
        with pytest.raises(SystemExit, match=word):
            tool.training_state(link, link_record, condition)
        with pytest.raises(ValueError, match=word):
            loader(link, link_record)
    # a --cross-version read: an older version's chain matches the job's own preregistration, not the current code's
    older = dict(fake="older version")
    first, _ = job("first", prereg=older); mark(first, "COMPLETE.json")
    resumed, resumed_record = job("resumed", prereg=older, resume_from=str(first))
    with pytest.raises(SystemExit, match="预登记"):
        tool.training_state(resumed, resumed_record, condition)
    own = lambda: workflow.read(resumed/"preregistration.json")
    assert tool.training_state(resumed, resumed_record, condition, own) == ("complete", first/"training"/condition)
    from po_jepa.runtime.addon import v7load                                          # the cross-version loader's walk
    assert v7load.training_dir(resumed, resumed_record, condition) == first/"training"/condition
    mark(resumed, "FAILED.json")
    assert tool.training_state(resumed, resumed_record, condition, own) == ("failed", resumed/"training"/condition)
    with pytest.raises(ValueError, match="FAILED.json"):                             # stops there as well
        v7load.training_dir(resumed, resumed_record, condition)


def test_a_stopped_training_of_another_preregistration_writes_nothing(stage1_data, stage1, real21, tmp_path, monkeypatch):
    """the stopped report is written only for the training this call describes (Codex ACTS1 P1)"""
    condition = stage1("double_well", "A3")
    job_root, job = _job(tmp_path, "double_well", condition, dict(checks.v7_variant()))
    root = job/"training"/condition; root.mkdir(parents=True)
    (root/"FAILED.json").write_text(json.dumps(NONFINITE))
    (job/"preregistration.json").write_text(json.dumps(dict(v7jobs.evaluation_registration(), updates=1)))
    _no_loader(monkeypatch)
    out = tmp_path/"report.json"
    with pytest.raises(SystemExit, match="预登记.*nothing written"):
        _tool("action_check").main(_status_args(job_root, stage1_data, out))
    (job/"preregistration.json").unlink()
    with pytest.raises(SystemExit, match="preregistration.json.*nothing written"):
        _tool("action_check").main(_status_args(job_root, stage1_data, out))
    assert not out.exists()


def test_cross_version_chain_reaches_the_cross_version_loader(stage1_data, stage1, real21, tmp_path, monkeypatch):
    """--cross-version: a chain written by an older version (its own preregistration on every level) is not refused by
    the training-state check; the cross-version loader decides (Codex ACTS1-fix1 P2)"""
    condition = stage1("double_well", "A3")
    variant = dict(checks.v7_variant())
    old_root, old = _job(tmp_path/"old", "double_well", condition, variant)
    (old/"training"/condition).mkdir(parents=True); (old/"training"/condition/"COMPLETE.json").write_text("{}")
    job_root, job = _job(tmp_path/"new", "double_well", condition, variant, resume_from=str(old))
    for folder in (old, job):
        (folder/"preregistration.json").write_text(json.dumps(dict(older="version")))
    tool = _tool("action_check")
    def reached(a, job_dir, job, device):
        raise SystemExit("cross-version loader reached")
    monkeypatch.setattr(tool, "_load_job", reached)
    args = _status_args(job_root, stage1_data, tmp_path/"report.json")
    with pytest.raises(SystemExit, match="预登记"):
        tool.main(args)
    with pytest.raises(SystemExit, match="cross-version loader reached"):
        tool.main(args+["--cross-version"])


def test_the_code_is_checked_before_anything_is_read(tmp_path, monkeypatch):
    """manifest_precheck runs before job.json / fit.json is opened, delivery_manifest before the fit or the truth
    (Codex ACTS1 P2); the plain-Python precheck agrees with workflow.verify_bundle"""
    import plan_v7
    from po_jepa.runtime import workflow
    tool, ref = _tool("action_check"), _tool("reference_predictors")
    assert tool.manifest_precheck() == workflow.verify_bundle() == MANIFEST_SHA()
    copy = tmp_path/"copy"; (copy/"tools").mkdir(parents=True)
    (copy/"MANIFEST.json").write_text(json.dumps(dict(files_sha256={"tools/a.py": hashlib.sha256(b"a").hexdigest()})))
    (copy/"tools"/"a.py").write_bytes(b"a")
    assert tool.manifest_precheck(copy) == hashlib.sha256((copy/"MANIFEST.json").read_bytes()).hexdigest()
    (copy/"tools"/"a.py").write_bytes(b"b")
    with pytest.raises(SystemExit, match="tools/a.py.*nothing read"):
        tool.manifest_precheck(copy)
    (copy/"tools"/"a.py").unlink()
    with pytest.raises(SystemExit, match="tools/a.py"):
        tool.manifest_precheck(copy)
    def changed(root=None):
        raise SystemExit("delivery check failed (sentinel)")
    def opened(*a, **k):
        raise AssertionError("read before the delivery check")
    import action_check as shared                  # the module reference_predictors imports
    for module in (tool, shared):
        monkeypatch.setattr(module, "manifest_precheck", changed)
    monkeypatch.setattr(plan_v7, "_job_env", opened)
    with pytest.raises(SystemExit, match="sentinel"):
        tool.main(["run", "--job", str(tmp_path/"no-job"), "--features", str(tmp_path), "--device", "cpu", "--split", "validation",
                   "--truth", str(tmp_path/"no-truth"), "--output", str(tmp_path/"r.json")])
    with pytest.raises(SystemExit, match="sentinel"):           # fit.json does not exist: never opened
        ref.main(["action-check", "--fit", str(tmp_path/"no-fit"), "--features", str(tmp_path), "--split", "validation",
                  "--truth", str(tmp_path/"no-truth"), "--output-dir", str(tmp_path/"ac")])
    monkeypatch.setattr(shared, "delivery_manifest", lambda precheck=None: changed())
    monkeypatch.setattr(ref, "load_fit", opened)
    monkeypatch.setattr(shared, "load_truth", opened)
    import argparse
    with pytest.raises(SystemExit, match="sentinel"):
        ref.cmd_action_check(argparse.Namespace(output_dir=tmp_path/"ac2", device="cpu", fit=tmp_path, features=tmp_path,
                                                split="validation", truth=tmp_path, limit=None, probe=None), "x")


def test_a_failure_record_of_another_condition_is_refused(stage1_data, stage1, real21, tmp_path, monkeypatch):
    condition = stage1("double_well", "A3")
    job_root, job = _job(tmp_path, "double_well", condition, dict(checks.v7_variant()))
    root = job/"training"/condition; root.mkdir(parents=True)
    (root/"FAILED.json").write_text(json.dumps(dict(NONFINITE, condition="po_jepa_full")))
    _registered(job)
    _no_loader(monkeypatch)
    with pytest.raises(SystemExit, match="not the failure record of a matched_transformer training"):
        _tool("action_check").main(_status_args(job_root, stage1_data, tmp_path/"report.json"))
    assert not (tmp_path/"report.json").exists()


# ---------------------------------------------------------------- reference predictors on a Stage 1 dataset

def test_reference_action_check_on_the_validation_split(stage1_data, real21, active, tmp_path, monkeypatch):
    """fit and action-check --split validation on double_well~encoder=vjepa21,prand=train: the rows that take actions
    (dmdS) respond to the swap, the rows that do not read exactly 0; reports carry status = ok."""
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")
    for name in ENVS:                                    # the reference tools run without any variant switch
        monkeypatch.delenv(name, raising=False)
    active(SPECS["double_well"])
    features, truth = stage1_data["double_well"]["features"], stage1_data["double_well"]["truth"]
    ref = _tool("reference_predictors")
    assert ref.main(["fit", "--system", "double_well", "--variant", STAGE1["double_well"], "--trajectories", "40", "--features",
                     str(features), "--basis-trajectories", "8", "--output", str(tmp_path/"fit")]) == 0
    limited = tmp_path/"truth-2.json"
    _tool("action_check").main(["truth", "--system", "double_well", "--variant", STAGE1["double_well"], "--trajectories", "40",
                                "--features", str(features), "--split", "validation", "--limit", "2", "--output", str(limited)])
    assert ref.main(["action-check", "--fit", str(tmp_path/"fit"), "--features", str(features), "--split", "validation",
                     "--limit", "2", "--truth", str(limited), "--output-dir", str(tmp_path/"ac")]) == 0
    reports = {p.stem: json.loads(p.read_text()) for p in (tmp_path/"ac").glob("*.json")}
    assert set(reports) == {"identity", "mean_frame", "dmd_noact_r64", "dmd_noact_r256", "dmdS_r64", "dmdS_r256", "nn", "nn_noact"}
    for row, r in reports.items():
        assert r["status"] == "ok" and r["condition"] == f"reference:{row}" and r["split"] == "validation"
        assert r["delivery_manifest_sha256"] == MANIFEST_SHA()
        assert r["dataset"] == SPECS["double_well"].tag and r["overall"]["windows"] == 40 and r["overall"]["moved:swap"] > 0
        shift = r["overall"]["relative_shift:swap"]
        moved = [x["values"] for x in r["rows"] if not x["identical"]["swap"]]
        assert shift == pytest.approx(sum(x["shift:swap"] for x in moved)/sum(x["identity"] for x in moved), rel=1e-12, abs=0)
        if row in ("dmdS_r64", "dmdS_r256", "nn"):
            assert shift > .01, row
        else:
            assert shift == 0., row

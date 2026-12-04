"""tools/beyond_horizon.py: beyond-training-horizon comparison (evaluation only, 2026-12-02).

Fake features from tools/encode_v7.py --fake-encoder (as test_s25c_long_horizon), read as real. Dataset double_well:40:
validation 32-35, test 36-39 (every test trajectory has all five start ticks, so start 0 is registered for all).
"""

import copy
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from po_jepa import datasets
from po_jepa.runtime import cache, comparison, data, evaluation
from po_jepa.runtime.addon import d4
from test_s25c_long_horizon import ActionToy, _encode, active, real          # noqa: F401 - fixtures
from test_training import e06_config

ROOT = Path(__file__).resolve().parents[1]
BASE = datasets.parse("double_well:40")
VALIDATION_IDS, TEST_IDS = tuple(range(32, 36)), tuple(range(36, 40))


def _tool():
    spec = importlib.util.spec_from_file_location("beyond_horizon_tool", ROOT/"tools/beyond_horizon.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


bh = _tool()


@pytest.fixture(scope="module")
def features(tmp_path_factory):
    root = tmp_path_factory.mktemp("beyond")/"base"
    r = _encode(root, "", splits="validation,test")
    assert r.returncode == 0, r.stderr
    return root


def _windows(features, split, tid):
    return {t: bh.load_window(features, split, tid, t, "cpu") for t in bh.TIMES}


# ---------------------------------------------------------------- definitions

def test_names_strata_and_routes():
    assert bh.TIMES == (1., 2., 3., 4., 8., 12., 16., 24., 32.)
    assert bh.value_names(("unit", "direct"))[:4] == ("unit:T=1", "direct:T=1", "unit:T=2", "direct:T=2")
    assert len(bh.value_names(("unit", "direct"))) == 18 and bh.value_names(("unit",))[-1] == "unit:T=32"
    assert [bh.stratum(t) for t in bh.TIMES] == ["trained"]*2+["time_heldout", "trained", "trained", "time_heldout"]+["beyond"]*3
    bh.check_routes("po_jepa_full", ("unit",)); bh.check_routes("transformer_consistency", ("unit", "direct"))
    bh.check_routes("vjepa2_ac", ("direct", "window8")); bh.check_routes("vjepa2_ac_small", ("window8",))
    bh.check_routes("identity", ("direct",))
    for condition, routes in (("vjepa2_ac_small", ("unit", "direct")), ("vjepa2_ac", ("unit",)), ("identity", ("unit",)),
                              ("transformer_consistency", ("direct", "window8")), ("po_jepa_full", ("window8",))):
        with pytest.raises(ValueError):
            bh.check_routes(condition, routes)
    assert bh.value_names(("direct", "window8"))[-4:] == ("direct:T=24", "window8:T=24", "direct:T=32", "window8:T=32")
    assert len(bh.value_names(("direct", "window8"))) == 9+4
    parse = bh._choice(bh.ROUTES, "--routes")
    assert parse("direct,unit") == ("unit", "direct")
    assert bh._choice(bh.ROUTES, "--routes")("window8,direct") == ("direct", "window8")
    for bad in ("", "unit,unit", "relay8", "unit,x"):
        with pytest.raises(Exception):
            parse(bad)


# ---------------------------------------------------------------- the routes on real cache windows

def test_routes_equal_the_formal_evaluation_definitions(features, real, active):
    """unit:T = d(evaluation.unit_rollout on the T-cycle window), direct:T = d(evaluation.point_metrics' direct), bit for bit."""
    active(BASE)
    model, config = ActionToy(), e06_config()
    windows = _windows(features, "test", 37)
    values, errors = bh.trajectory_values(model, windows, config, ("unit", "direct"))
    assert errors == {} and tuple(values) == bh.value_names(("unit", "direct"))
    for t in bh.TIMES:
        w = windows[t]
        if t <= 12:                                   # the formal evaluation's own window reader gives the same window
            q = evaluation.EvaluationQuery(37, 0, t, 16, "point")
            v = evaluation.load_test_window(features, q, "cpu")
            assert torch.equal(v.inputs.raw_z, w.inputs.raw_z) and torch.equal(v.target.raw_z, w.target.raw_z)
            for field in ("starts", "ends", "u_values", "n_segments", "segment_valid", "duration"):
                assert torch.equal(getattr(v.inputs.controls, field), getattr(w.inputs.controls, field)), field
        rolled = evaluation.unit_rollout(model, w.inputs.raw_z, w.inputs.controls, w.inputs.duration, w.inputs.grid)
        assert values[f"unit:T={t:g}"] == float(comparison.jepa_distance(rolled, w.target.raw_z, config=config).per_sample[0])
        tau = w.inputs.duration*.5
        pair = comparison.split_action_segments(w.inputs.controls, tau=tau, sigma=tau)
        direct = model(w.inputs.raw_z, comparison.concatenate_action_segments(pair.first, pair.second), w.inputs.duration, w.inputs.grid)
        assert values[f"direct:T={t:g}"] == float(comparison.jepa_distance(direct, w.target.raw_z, config=config).per_sample[0])
    raw = np.load(features/"0037"/"raw_z.npy").astype(np.float32)
    assert torch.equal(windows[32.].target.raw_z[0], torch.from_numpy(raw[32]))
    assert values["unit:T=1"] == values["direct:T=1"] and values["unit:T=32"] != values["direct:T=32"]
    model.calls.clear()                               # one 32-step chain, then one direct call per t
    bh.trajectory_values(model, windows, config, ("unit", "direct"))
    assert model.calls == [1.]*32+list(bh.TIMES)
    model.calls.clear()
    only, _ = bh.trajectory_values(model, windows, config, ("direct",))
    assert model.calls == list(bh.TIMES) and all(only[k] == values[k] for k in only)


def test_ac_routes_are_its_own_rollout_full_and_windowed(features, real, active):
    """AC: direct:T is ACPredictor.forward (T-step autoregression with full context); window8:T (T > 8) is
    ac_context_check.windowed_rollout with W = 8 on the same T-cycle window, and it does cut the context."""
    from po_jepa import ac_baseline
    active(BASE)
    torch.manual_seed(0)
    model, config = ac_baseline.ACPredictor(ac_baseline.SMALL).eval(), e06_config()
    windows = _windows(features, "test", 38)
    values, errors = bh.trajectory_values(model, windows, config, ("direct", "window8"))
    assert errors == {} and tuple(values) == bh.value_names(("direct", "window8"))
    context = bh._tool_module("ac_context_check")
    dist = lambda p, t: float(comparison.jepa_distance(p, windows[t].target.raw_z, config=config).per_sample[0])
    with torch.no_grad():
        for t in (12., 32.):
            w = windows[t]
            assert values[f"window8:T={t:g}"] == dist(context.windowed_rollout(model, w.inputs.raw_z, w.inputs.controls,
                                                                              w.inputs.duration, w.inputs.grid, 8), t)
            assert values[f"direct:T={t:g}"] == dist(model(w.inputs.raw_z, w.inputs.controls, w.inputs.duration, w.inputs.grid), t)
            assert values[f"window8:T={t:g}"] != values[f"direct:T={t:g}"]
    stats, bad = bh.equivalence([dict(trajectory_id=38, values=values)],
                                {("point", 38, 0, 8., 16): dict(future_jepa_distance=values["direct:T=8"])}, ("direct", "window8"))
    assert bad == [] and set(stats) == {"direct"} and stats["direct"]["compared"] == 1


class _SegmentCount(torch.nn.Module):
    """Output depends on the number of action segments (as in test_addon_d4): the formal direct prediction splits the
    actions at T/2 and concatenates them, which adds a segment when T/2 falls inside one (T = 3 here)."""
    def forward(self, raw, controls, duration, grid):
        return raw+.01*torch.as_tensor(controls.n_segments).to(raw)[:, None, None]


def test_direct_uses_the_split_and_concatenated_actions(features, real, active):
    active(BASE)
    model, config = _SegmentCount().eval(), e06_config()
    windows = _windows(features, "test", 36)
    values, _ = bh.trajectory_values(model, windows, config, ("direct",))
    w = windows[3.]
    plain = float(comparison.jepa_distance(model(w.inputs.raw_z, w.inputs.controls, w.inputs.duration, w.inputs.grid),
                                           w.target.raw_z, config=config).per_sample[0])
    donor = bh.load_window(features, "test", 37, 3., "cpu")
    formal, _ = evaluation.point_metrics(model, w, donor, evaluation.EvaluationQuery(36, 0, 3., 16, "point"), config)
    assert values["direct:T=3"] == formal["future_jepa_distance"] != plain


def _model_check(output):
    """A check written the way the model code writes them (baselines.py: "nonfinite Transformer raw prediction")."""
    if not torch.isfinite(output).all():
        raise ValueError("nonfinite Transformer raw prediction")
    return output


class _Fails(ActionToy):
    """On the n-th unit call and on the listed direct calls at T = 24 (both counted from 1 over the model's life;
    direct_fails=None: every one) the output overflows and the model's own check raises, as a diverging model does.
    error: raise this instead on the n-th unit call."""
    def __init__(self, unit_step, error=None, direct_fails=None):
        super().__init__()
        self.unit_step, self.error, self.units, self.direct_fails, self.directs = unit_step, error, 0, direct_fails, 0

    def forward(self, raw, controls, duration, grid):
        t = float(duration[0])
        output = super().forward(raw, controls, duration, grid)
        if t == 1.:
            self.units += 1
            if self.units == self.unit_step:
                if self.error is not None:
                    raise self.error
                output = output*float("inf")
        if t == 24.:
            self.directs += 1
            if self.direct_fails is None or self.directs in self.direct_fails:
                output = output*float("inf")
        return _model_check(output)


def test_failures_are_recorded_from_the_failing_step(features, real, active):
    active(BASE)
    windows = _windows(features, "test", 36)
    good, _ = bh.trajectory_values(ActionToy(), windows, e06_config(), ("unit", "direct"))
    values, errors = bh.trajectory_values(_Fails(10), windows, e06_config(), ("unit", "direct"))
    assert [(e["at"], e["type"], e["kind"]) for e in errors["unit"]] == [("step 10", "ValueError", "numerical")]
    assert errors["unit"][0]["evidence"]["variable"] == "output" and errors["unit"][0]["evidence"]["file"] == "test_beyond_horizon.py"
    assert [(e["at"], e["kind"]) for e in errors["direct"]] == [("T=24", "numerical")]
    json.dumps(errors)
    for t in bh.TIMES:
        assert values[f"unit:T={t:g}"] == (good[f"unit:T={t:g}"] if t < 10 else None)
        assert values[f"direct:T={t:g}"] == (None if t == 24. else good[f"direct:T={t:g}"])
    with pytest.raises(torch.cuda.OutOfMemoryError):            # resource errors are not recorded as divergence
        bh.trajectory_values(_Fails(3, torch.cuda.OutOfMemoryError("CUDA out of memory")), windows, e06_config(), ("unit",))
    with pytest.raises(RuntimeError, match="out of memory"):
        bh.trajectory_values(_Fails(3, RuntimeError("CUDA error: out of memory")), windows, e06_config(), ("unit",))
    rows = [dict(values=values), dict(values=good)]
    m = bh.means(rows, ("unit", "direct"))
    assert m["unit:T=12"] == dict(mean=good["unit:T=12"], n=1, failed=1)
    assert m["unit:T=8"]["mean"] == pytest.approx(good["unit:T=8"]) and m["unit:T=8"]["failed"] == 0


def test_nonfinite_output_or_distance_is_numerical(features, real, active):
    active(BASE)

    class Blows(ActionToy):
        def forward(self, raw, controls, duration, grid):
            out = super().forward(raw, controls, duration, grid)
            return out*float("inf") if float(duration[0]) == 16. else out
    values, errors = bh.trajectory_values(Blows(), _windows(features, "test", 36), e06_config(), ("direct",))
    assert values["direct:T=16"] is None and values["direct:T=12"] is not None and values["direct:T=24"] is not None
    assert [(e["at"], e["type"], e["kind"]) for e in errors["direct"]] == [("T=16", "NumericalFailure", "numerical")]

    class Step9(ActionToy):                              # nonfinite output at one unit step: stops the chain there
        def forward(self, raw, controls, duration, grid):
            out = super().forward(raw, controls, duration, grid)
            return out*float("nan") if len(self.calls) == 9 else out
    values, errors = bh.trajectory_values(Step9(), _windows(features, "test", 36), e06_config(), ("unit",))
    assert [(e["at"], e["type"], e["kind"]) for e in errors["unit"]] == [("step 9", "NumericalFailure", "numerical")]
    assert values["unit:T=8"] is not None and values["unit:T=12"] is None


def _raised(function):
    try:
        function()
    except Exception as error:                           # noqa: BLE001
        return error
    raise AssertionError("did not raise")


def test_nonfinite_evidence():
    """Codex BH1-fix2 P2: a "finite" message counts as numerical only when the tensor the raising check tested is
    non-finite. The checks below are written like the model code's (dynamics.py, model.py, baselines.py)."""
    inf, nan = float("inf"), float("nan")

    def mixed(result):                                   # model.py _project: dtype and finiteness in one message
        if result.dtype != torch.float32 or not torch.isfinite(result).all():
            raise ValueError("projection output must be finite float32")

    def several(total, rows, used):                      # dynamics.py: a generator over several tensors
        if any(not torch.isfinite(value).all() for value in (total, rows, used)):
            raise ValueError("bounded-expansion routing must be finite")

    def scalar(defect):
        if not math.isfinite(defect) or defect > 1e-4:
            raise ValueError("defect must be finite and small")

    def unrelated(x, mask):                              # a non-finite local that the check does not test
        if x.dtype != torch.float32:
            raise ValueError("x must be finite float32")

    def no_isfinite(x):
        if x.shape != (3,):
            raise ValueError("x must be finite [3]")

    def multiline(x):
        if not torch.isfinite(x).all():
            raise ValueError("x must be finite "
                             "float32")

    def bare(x):
        raise ValueError("x must be finite")

    def attribute(result):                               # dynamics.py style: a field of a result object
        if result.values.dtype != torch.float32 or not torch.isfinite(result.values).all():
            raise ValueError("nonlinear contribution must be finite float32")

    def listed(effective):
        if any(not torch.isfinite(value).all() for value in effective):
            raise ValueError("bounded weights must be finite")

    def shadowed(values):                                # Codex BH1-fix3 P3: the generator's v is not the outer v
        v = float("nan")
        if any(type(v) is not float or not math.isfinite(v) for v in values):
            raise ValueError("values must be finite float")

    def shadowed_tensor(items):
        value = torch.tensor([nan])
        if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in items):
            raise ValueError("items must be finite float32")

    def computed(x):                                     # isfinite on a call result: not looked at
        if not torch.isfinite(x.sum()).all():
            raise ValueError("sum must be finite")

    ok, bad64 = torch.ones(3), torch.ones(3, dtype=torch.float64)
    kind = lambda function: bh.failure_kind(_raised(function))
    found = kind(lambda: mixed(torch.tensor([1., inf])))
    assert found[0] == "numerical" and (found[1]["variable"], found[1]["file"]) == ("result", "test_beyond_horizon.py")
    assert "must be finite float32" in Path(__file__).read_text().splitlines()[found[1]["line"]-1]          # the raise line
    assert kind(lambda: mixed(bad64)) == ("execution", None)                   # the BH1-fix2 probe: finite float64 inside the model
    assert kind(lambda: several(ok, torch.tensor([nan]), ok))[1]["variable"] == "rows"
    assert kind(lambda: scalar(inf))[1]["variable"] == "defect" and kind(lambda: scalar(.5)) == ("execution", None)
    assert kind(lambda: unrelated(bad64, torch.tensor([-inf]))) == ("execution", None)
    assert kind(lambda: no_isfinite(torch.tensor([nan]))) == ("execution", None)
    assert kind(lambda: multiline(torch.tensor([nan])))[0] == "numerical"
    assert kind(lambda: bare(torch.tensor([nan]))) == ("execution", None)      # no `if` around the raise: nothing was tested
    holder = lambda values: type("Result", (), dict(values=values))()
    assert kind(lambda: attribute(holder(torch.tensor([nan]))))[1]["variable"] == "result.values"
    assert kind(lambda: attribute(holder(bad64))) == ("execution", None)
    assert kind(lambda: listed([ok, torch.tensor([inf])]))[1]["variable"] == "effective"
    assert kind(lambda: computed(torch.tensor([nan]))) == ("execution", None)
    assert kind(lambda: shadowed([1])) == ("execution", None)                  # the failure is the type, the outer NaN is unrelated
    assert kind(lambda: shadowed([1., inf]))[1]["variable"] == "values"
    assert kind(lambda: shadowed_tensor([bad64])) == ("execution", None)
    assert kind(lambda: shadowed_tensor([ok, torch.tensor([inf])]))[1]["variable"] == "items"
    assert kind(lambda: _model_check(torch.tensor([inf])))[1]["variable"] == "output"
    assert bh.failure_kind(ValueError("nonfinite Transformer raw prediction")) == ("execution", None)   # never raised: no traceback
    assert bh.failure_kind(bh.NumericalFailure("x")) == ("numerical", None)
    assert bh.failure_kind(torch.linalg.LinAlgError("linalg.eigh: the algorithm failed to converge")) == ("numerical", None)
    for error in (TypeError("simulated API mismatch"), ValueError("coefficients must match context batch and modes"),
                  RuntimeError("shape mismatch"), KeyError("T=3"), AttributeError("no attribute predict_frames")):
        assert bh.failure_kind(error) == ("execution", None), error
    wrong = _raised(lambda: mixed(torch.tensor([nan])))                         # an exception type other than ValueError
    assert bh.failure_kind(TypeError(str(wrong)).with_traceback(wrong.__traceback__)) == ("execution", None)


def test_the_real_model_checks(features, real, active):
    """The model code's own checks, raised for real: validate_inputs (mixed message) on a finite float64 input is an
    execution error, on a non-finite input numerical; an overflowing Transformer baseline is numerical."""
    from po_jepa import baselines
    active(BASE)
    w = _windows(features, "test", 36)[4.].inputs
    check = lambda raw: baselines.validate_inputs(raw, w.controls, w.duration, w.grid, w.raw_z.shape[-1], w.raw_z.device)
    check(w.raw_z)
    message = "raw must be finite model-device float32 [B,N,encoder_dim]"
    error = _raised(lambda: check(w.raw_z.double()))
    assert str(error) == message and bh.failure_kind(error) == ("execution", None)
    error = _raised(lambda: check(w.raw_z[..., :-1]))                # finite, wrong encoder_dim
    assert str(error) == message and bh.failure_kind(error) == ("execution", None)
    error = _raised(lambda: check(w.raw_z*float("nan")))
    assert str(error) == message and bh.failure_kind(error)[0] == "numerical" and bh.failure_kind(error)[1]["variable"] == "raw"

    torch.manual_seed(0)
    model = baselines.TokenTransformer(baselines.TransformerSpec(encoder_dim=w.raw_z.shape[-1], feedforward=128)).eval()
    windows = _windows(features, "test", 36)
    values, errors = bh.trajectory_values(model, windows, e06_config(), ("unit", "direct"))
    assert errors == {} and all(v is not None for v in values.values())
    with torch.no_grad():
        model.p_out.weight.mul_(1e38)                    # the readout overflows float32
        model.p_out.bias.fill_(3e38)
    values, errors = bh.trajectory_values(model, windows, e06_config(), ("unit", "direct"))
    assert all(v is None for v in values.values())
    first = errors["unit"][0]
    assert (first["at"], first["message"], first["kind"]) == ("step 1", "nonfinite Transformer raw prediction", "numerical")
    assert first["evidence"]["variable"] == "output" and first["evidence"]["file"] == "baselines.py"
    assert len(errors["direct"]) == len(bh.TIMES) and {e["kind"] for e in errors["direct"]} == {"numerical"}


@pytest.mark.parametrize("part", ["dynamics", "p_in"])
def test_a_diverging_po_jepa_model_is_numerical(part):
    """The real PO-JEPA predictor with part of its weights scaled until float32 overflows: whichever of its own checks
    fires first (their messages say "... must be finite float32"), the tested tensor is non-finite, so it is numerical."""
    from test_c3_mode_ablation import GRID, durations, make_model
    from test_s28b_dyadic_zero_init import make_controls, make_z
    model = make_model().eval()
    z, controls, duration = make_z(1), make_controls([2.]), durations(2.)
    with torch.no_grad():
        assert torch.isfinite(model(z, controls, duration, GRID)).all()
        for name, parameter in model.named_parameters():
            if part in name:
                parameter.mul_(1e25)
        error = _raised(lambda: model(z, controls, duration, GRID))
    kind, evidence = bh.failure_kind(error)
    assert isinstance(error, ValueError) and "finite float32" in str(error)
    assert kind == "numerical" and evidence["file"] == "dynamics.py" and evidence["variable"]


def test_execution_errors_are_not_divergence(features, real, active):
    """Codex BH1 P2, BH1-fix1 P2, BH1-fix2 P2: an interface error or a bug is recorded as kind "execution" (the report
    is then invalid), also when its message mentions "finite"."""
    from po_jepa import baselines
    active(BASE)
    windows = _windows(features, "test", 36)
    good, _ = bh.trajectory_values(ActionToy(), windows, e06_config(), ("unit", "direct"))
    values, errors = bh.trajectory_values(_Fails(5, TypeError("simulated API mismatch")), windows, e06_config(), ("unit",))
    assert [(e["at"], e["kind"]) for e in errors["unit"]] == [("step 5", "execution")] and "evidence" not in errors["unit"][0]
    assert values["unit:T=4"] == good["unit:T=4"] and values["unit:T=8"] is None
    counts, first = bh.failure_counts([dict(trajectory_id=36, errors=errors), dict(trajectory_id=37, errors={})])
    assert counts == dict(numerical=0, execution=1) and (first["trajectory_id"], first["route"], first["at"]) == (36, "unit", "step 5")

    # BH1-fix1: step 14 returns a finite tensor of the wrong shape (or dtype). The tool stops there with an execution
    # error; it is not passed on to step 15, where the model's own input check would say "... finite ...".
    for wrong in (lambda out: out[:, :-1], lambda out: out.double()):
        class Wrong(ActionToy):
            def forward(self, raw, controls, duration, grid):
                baselines.validate_inputs(raw, controls, duration, grid, raw.shape[-1], raw.device)   # the real mixed check
                out = super().forward(raw, controls, duration, grid)
                return wrong(out) if len(self.calls) == 14 else out
        values, errors = bh.trajectory_values(Wrong(), windows, e06_config(), ("unit",))
        assert [(e["at"], e["type"], e["kind"]) for e in errors["unit"]] == [("step 14", "TypeError", "execution")]
        assert "expected" in errors["unit"][0]["message"]
        assert values["unit:T=12"] == good["unit:T=12"] and values["unit:T=16"] is None

    # BH1-fix2: inside the model a finite float64 tensor reaches a mixed check before anything is returned, on one call
    # only (step 14, after 13 calls of the same structure completed): execution, whatever completed before
    class InternalFloat64(ActionToy):
        def forward(self, raw, controls, duration, grid):
            hidden = raw.double() if len(self.calls) == 13 else raw
            if hidden.dtype != torch.float32 or not torch.isfinite(hidden).all():
                raise ValueError("projection output must be finite float32")
            return super().forward(raw, controls, duration, grid)
    values, errors = bh.trajectory_values(InternalFloat64(), windows, e06_config(), ("unit",))
    assert [(e["at"], e["type"], e["kind"]) for e in errors["unit"]] == [("step 14", "ValueError", "execution")]
    assert "evidence" not in errors["unit"][0] and values["unit:T=12"] == good["unit:T=12"] and values["unit:T=16"] is None

    class InternalOverflow(InternalFloat64):             # the same check, but the tensor really is non-finite: numerical
        def forward(self, raw, controls, duration, grid):
            hidden = raw*float("inf") if len(self.calls) == 13 else raw
            if hidden.dtype != torch.float32 or not torch.isfinite(hidden).all():
                raise ValueError("projection output must be finite float32")
            return ActionToy.forward(self, raw, controls, duration, grid)
    values, errors = bh.trajectory_values(InternalOverflow(), windows, e06_config(), ("unit",))
    assert [(e["at"], e["kind"], e["evidence"]["variable"]) for e in errors["unit"]] == [("step 14", "numerical", "hidden")]

    class NotATensor(ActionToy):
        def forward(self, raw, controls, duration, grid):
            return None
    _, errors = bh.trajectory_values(NotATensor(), windows, e06_config(), ("direct",))
    assert len(errors["direct"]) == len(bh.TIMES) and {e["kind"] for e in errors["direct"]} == {"execution"}


# ---------------------------------------------------------------- data

def test_load_window_splits_and_checks(features, real, active):
    active(BASE)
    w = bh.load_window(features, "validation", 33, 32., "cpu")
    raw = np.load(features/"0033"/"raw_z.npy").astype(np.float32)
    assert w.inputs.split == "validation" and torch.equal(w.target.raw_z[0], torch.from_numpy(raw[32]))
    assert float(w.target.target_time_seconds[0]) == 8. and float(w.inputs.controls.duration[0]) == 32.
    with pytest.raises(ValueError, match="validation trajectory"):
        bh.load_window(features, "validation", 36, 16., "cpu")
    with pytest.raises(ValueError, match="test trajectory"):
        bh.load_window(features, "test", 33, 16., "cpu")
    with pytest.raises(ValueError):
        bh.load_window(features, "train", 3, 16., "cpu")
    with pytest.raises(ValueError, match="one of"):
        bh.load_window(features, "test", 36, 6., "cpu")
    with pytest.raises(ValueError, match="one of"):
        bh.load_window(features, "test", 36, 64., "cpu")
    approved = data.approved_cache_metadata(features, splits=("test",))
    other = copy.deepcopy(approved); other["manifest_sha256_by_id"][36] = "f"*64
    with pytest.raises(ValueError, match="identity/source"):
        bh.load_window(features, "test", 36, 16., "cpu", other)
    active(datasets.parse("double_well~horizon=64:40"))
    with pytest.raises(ValueError, match="32-tick base scene"):
        bh.load_window(features, "test", 36, 16., "cpu")


class _BufferBumper(ActionToy):
    def forward(self, *args):
        self.count += 1
        return super().forward(*args)


def test_evaluate_both_splits_and_state_guard(features, real, active):
    active(BASE)
    model, config = ActionToy(), e06_config()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rows = bh.evaluate(model, features, config, "cpu", ("unit", "direct"), ("validation", "test"))
    assert [r["trajectory_id"] for r in rows["validation"]] == list(VALIDATION_IDS)
    assert [r["trajectory_id"] for r in rows["test"]] == list(TEST_IDS) and model.training
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    one, _ = bh.trajectory_values(model, _windows(features, "validation", 34), config, ("unit", "direct"))
    assert rows["validation"][2]["values"] == one
    assert len(bh.evaluate(model, features, config, "cpu", ("direct",), ("test",), limit=2)["test"]) == 2
    with pytest.raises(RuntimeError, match="changed parameters"):
        bh.evaluate(_BufferBumper(), features, config, "cpu", ("direct",), ("test",), limit=1)


# ---------------------------------------------------------------- equivalence with the formal evaluation

def _reference(test_rows, change=None):
    ref = {}
    for row in test_rows:
        for t in bh.EQUIVALENCE_TIMES:
            ref[("point", row["trajectory_id"], 0, t, 16)] = dict(
                future_jepa_distance=row["values"][f"direct:T={t:g}"], rollout_future_jepa_distance=row["values"][f"unit:T={t:g}"])
            ref[("point", row["trajectory_id"], 5, t, 16)] = dict(future_jepa_distance=-1., rollout_future_jepa_distance=-1.)
    return ref


def test_equivalence_rules(features, real, active):
    active(BASE)
    rows = bh.evaluate(ActionToy(), features, e06_config(), "cpu", ("unit", "direct"), ("test",))["test"]
    ref = _reference(rows)
    stats, bad = bh.equivalence(rows, ref, ("unit", "direct"))
    assert bad == [] and stats["unit"]["compared"] == stats["direct"]["compared"] == 4*6
    assert stats["unit"]["bitwise_equal"] == 24 and stats["direct"]["max_abs_diff"] == 0.
    key = ("point", 37, 0, 12., 16)
    old = ref[key]["rollout_future_jepa_distance"]
    ref[key] = dict(ref[key], rollout_future_jepa_distance=old*(1+5e-7))           # inside the tolerance, not bitwise
    stats, bad = bh.equivalence(rows, ref, ("unit", "direct"))
    assert bad == [] and stats["unit"]["bitwise_equal"] == 23
    ref[key] = dict(ref[key], rollout_future_jepa_distance=old+1e-4)
    stats, bad = bh.equivalence(rows, ref, ("unit", "direct"))
    assert stats["unit"]["outside_tolerance"] == 1 and bad == [dict(trajectory_id=37, T=12., route="unit", new=rows[1]["values"]["unit:T=12"], old=old+1e-4)]
    stats, bad = bh.equivalence(rows, ref, ("direct",))                               # only the routes that were computed
    assert bad == [] and set(stats) == {"direct"}
    ref = _reference(rows)
    ref[("point", 38, 0, 4., 16)] = dict(ref[("point", 38, 0, 4., 16)], future_jepa_distance=None)
    stats, bad = bh.equivalence(rows, ref, ("direct",))
    assert stats["direct"]["failed_on_one_side"] == 1 and len(bad) == 1
    del ref[("point", 39, 0, 1., 16)]                                                 # start 0 not registered there
    stats, _ = bh.equivalence(rows, ref, ("unit",))
    assert stats["unit"]["compared"] == 23


# ---------------------------------------------------------------- the tool

@pytest.fixture
def job(tmp_path, monkeypatch, active):
    active(BASE)
    folder = tmp_path/"job"/"run"/"job"; folder.mkdir(parents=True)
    (folder/"job.json").write_text(json.dumps(dict(seed=1703, updates=10000, dataset=BASE.tag, condition="transformer_consistency")))
    monkeypatch.setattr(os, "environ", dict(os.environ))       # _job_env sets environment variables
    loaded = {}

    def fake_load(job_dir, record, features, device):
        loaded.update(job_dir=job_dir, condition=record["condition"], features=features)
        return ActionToy(), e06_config(), dict(best=dict(step=500, checkpoint_sha256="c"*64), fake=True)
    monkeypatch.setattr(bh, "_load", fake_load)
    return tmp_path, loaded


def _main(tmp, features, out="out.json", routes="unit,direct", splits="validation,test", extra=()):
    return bh.main(["--job", str(tmp/"job"), "--features", str(features), "--routes", routes, "--splits", splits,
                    "--output", str(tmp/out), "--device", "cpu", *extra])


def test_tool_writes_report_and_checks_equivalence(job, features, real, monkeypatch):
    tmp, loaded = job
    seen = {}

    def reference(job_dir, condition):
        seen.update(job_dir=job_dir, condition=condition)
        rows = bh.evaluate(ActionToy(), features, e06_config(), "cpu", ("unit", "direct"), ("test",))["test"]
        return _reference(rows)
    monkeypatch.setattr(d4, "reference_rows", reference)
    assert _main(tmp, features) == 0
    assert loaded["condition"] == seen["condition"] == "transformer_consistency" and loaded["job_dir"] == seen["job_dir"]
    r = json.loads((tmp/"out.json").read_text())
    assert (r["kind"], r["status"], r["problems"], r["seed"], r["dataset"]) == ("beyond_horizon", "passed", [], 1703, BASE.tag)
    assert r["counts"] == dict(validation=4, test=4, limit=None) and r["best"]["step"] == 500
    assert r["equivalence"]["stats"]["unit"]["compared"] == 24 and r["equivalence"]["mismatch_count"] == 0
    assert set(r["means"]["validation"]) == set(bh.value_names(("unit", "direct")))
    assert r["definitions"]["routes"] == ["unit", "direct"] and set(r["evaluation_source_sha256"]) == set(bh.EVALUATION_SOURCES)
    assert r["scientific_conclusions_verified"] is False and not (tmp/"out.json.partial").exists()
    assert r["spectral_fallbacks"] is None                       # FIX (N8): no graph spectrum in this toy model
    with pytest.raises(SystemExit, match="exists"):
        _main(tmp, features)
    monkeypatch.setattr(d4, "reference_rows", lambda job_dir, condition: {
        k: dict(v, future_jepa_distance=v["future_jepa_distance"]+1.) for k, v in reference(job_dir, condition).items()})
    assert _main(tmp, features, "bad.json") == 1                      # report written, exit status 1
    r = json.loads((tmp/"bad.json").read_text())
    assert r["status"] == "failed" and r["equivalence"]["mismatch_count"] == 24 and "differ" in r["problems"][0]

    def broken(job_dir, condition):
        raise ValueError("reference evaluation queries differ")
    monkeypatch.setattr(d4, "reference_rows", broken)
    assert _main(tmp, features, "noref.json", routes="direct", splits="test") == 1
    r = json.loads((tmp/"noref.json").read_text())
    assert "not comparable" in r["problems"][0] and r["counts"] == dict(test=4, limit=None)


def test_tool_marks_the_report_failed_on_an_execution_error(job, features, real, monkeypatch):
    """Codex BH1 P2: equivalence passes on direct, but window8-style breakage (here: the unit route raising TypeError)
    must not leave a "passed" report that the summary would then use with the broken route dropped."""
    tmp, _ = job
    good = bh.evaluate(ActionToy(), features, e06_config(), "cpu", ("unit", "direct"), ("test",))["test"]
    monkeypatch.setattr(d4, "reference_rows", lambda job_dir, condition: {
        k: dict(future_jepa_distance=v["future_jepa_distance"]) for k, v in _reference(good).items()})
    monkeypatch.setattr(bh, "EQUIVALENCE", dict(direct="future_jepa_distance"))       # only direct is checked, as for AC
    load = lambda model: monkeypatch.setattr(bh, "_load", lambda *a: (model, e06_config(), dict(best=dict(step=1, checkpoint_sha256="c"*64))))
    load(_Fails(20, TypeError("simulated API mismatch"), direct_fails=(2,)))
    assert _main(tmp, features, "exec.json", splits="test") == 1
    r = json.loads((tmp/"exec.json").read_text())
    assert r["status"] == "failed" and r["equivalence"]["mismatch_count"] == 0
    assert r["failures"]["test"] == dict(numerical=1, execution=1)       # direct T=24 on trajectory 37; the 20th unit call
    assert "1 execution errors on test" in r["problems"][0] and "TypeError" in r["problems"][0]
    load(_Fails(20, direct_fails=None))
    assert _main(tmp, features, "num.json", splits="test") == 0                        # numerical failures alone keep it valid
    r = json.loads((tmp/"num.json").read_text())
    assert r["status"] == "passed" and r["failures"]["test"] == dict(numerical=5, execution=0)
    assert (r["means"]["test"]["unit:T=24"]["n"], r["means"]["test"]["unit:T=24"]["failed"]) == (3, 1)
    assert r["means"]["test"]["direct:T=24"] == dict(mean=None, n=0, failed=4)         # diverges on every trajectory: still numerical
    items = [e for row in r["rows"]["test"] for group in row["errors"].values() for e in group]
    assert len(items) == 5 and all(e["kind"] == "numerical" and e["evidence"]["variable"] == "output" for e in items)
    load(_Fails(20, ValueError("projection output must be finite float32")))           # a "finite" message without evidence
    assert _main(tmp, features, "unconfirmed.json", splits="test") == 1
    r = json.loads((tmp/"unconfirmed.json").read_text())
    assert r["status"] == "failed" and r["failures"]["test"] == dict(numerical=4, execution=1)
    assert "not confirmed as numerical divergence" in r["problems"][0] and "finite float32" in r["problems"][0]


def test_tool_refuses_bad_arguments(job, features, real, monkeypatch):
    tmp, _ = job
    with pytest.raises(SystemExit):
        _main(tmp, features, splits="validation")                     # test is always reported
    with pytest.raises(SystemExit):
        _main(tmp, features, routes="relay8")
    (tmp/"job"/"run"/"job"/"job.json").write_text(json.dumps(dict(seed=1703, updates=10000, dataset=BASE.tag, condition="vjepa2_ac_small")))
    with pytest.raises(SystemExit, match="direct and/or window8"):
        _main(tmp, features)
    (tmp/"job"/"run"/"job"/"job.json").write_text(json.dumps(dict(seed=1703, updates=10000, dataset="double_well~horizon=64-40",
                                                                   condition="transformer_consistency")))
    with pytest.raises(SystemExit, match="differs from the job"):
        _main(tmp, features)
    assert not any(tmp.glob("*.json"))


# ---------------------------------------------------------------- task table

def test_task_table_lines():
    import shlex, subprocess, sys
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/make_small_validation_jobs.py"), "--stage", "beyond-horizon"],
                       capture_output=True, text=True, env={k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")})
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    tool = [l for l in lines if l.startswith("python tools/beyond_horizon.py")]
    sections = [l for l in lines if l.startswith("# =====")]
    assert len(tool) == 28 and [s.split()[2] for s in sections] == ["BH-1", "BH-2", "BH-3", "BH-S"]
    assert lines[-1].startswith("python tools/summarize_beyond_horizon.py --results ../../results-small-validation/beyond-horizon ")
    outputs, seen = set(), {}
    for line in tool:
        a = bh._parse(shlex.split(line)[2:])
        condition = a.job.name
        bh.check_routes(condition, a.routes)
        label, scene, seed = a.output.parts[-4], a.output.parts[-3], a.output.parts[-2]
        assert a.output.name == f"{condition}.json" and a.job.parts[-3:-1] == (scene, seed) and a.features.name == f"{scene}-2000"
        assert (a.ac_checkpoint is not None) == (condition == "vjepa2_ac") and a.limit is None and a.device == "cuda:0"
        expected = dict(po_jepa_full=(("unit", "direct"), ("test",)), transformer_consistency=(("unit", "direct"), ("validation", "test")),
                        vjepa2_ac_small=(("direct", "window8"), ("validation", "test")), vjepa2_ac=(("direct", "window8"), ("validation", "test")),
                        identity=(("direct",), ("test",)))[condition]
        assert (a.routes, a.splits) == expected
        outputs.add(a.output)
        seen.setdefault((label, condition), set()).add((scene, seed))
    assert len(outputs) == 28
    inventory = bh._tool_module("summarize_beyond_horizon").table_inventory()      # what the summary will expect: the same 28
    assert {(o.parts[-4], o.parts[-3], int(o.parts[-2][4:]), o.stem) for o in outputs} == set(inventory)
    assert any("--keep-going" in l for l in lines if l.startswith("#"))
    s3 = {(sc, f"seed{x}") for sc in ("advection_diffusion", "double_well", "van_der_pol") for x in (1703,)}
    assert seen[("c3-supp-be", "po_jepa_full")] == seen[("c3-supp-sn1", "po_jepa_full")] == s3
    assert seen[("c3-supp-tf", "transformer_consistency")] == {(sc, f"seed{x}") for sc in ("double_well", "van_der_pol") for x in (1703, 1704, 1705)}
    assert len(seen[("v7.1", "vjepa2_ac_small")]) == 9 and seen[("v7.1", "vjepa2_ac")] == s3
    assert any("dyadic-invb-K16c-be/" in l for l in tool) and any("dyadic-invb-K16c-sn1/" in l for l in tool)

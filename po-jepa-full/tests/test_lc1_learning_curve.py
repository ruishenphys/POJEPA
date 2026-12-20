"""LC1: nested subsets and the frozen decision rule of the learning-curve pre-run (po_jepa.learning_curve, tools/lc_*).

Expected values are written out by hand from task sheet section 5; the synthetic runs use a per-trajectory pattern
shared by all runs, so paired differences are constant per trajectory and the bootstrap SE is zero unless a test
adds independent noise on purpose.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from po_jepa import datasets
from po_jepa import learning_curve as lc

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = lc.load_layout(ROOT/"configs"/"learning_curve"/"lc_prerun_layout.json")
TOY = lc.Layout(base_train=1600, validation=range(1600, 1800), test=range(1800, 2000), extension_start=2000,
                systems={"toy": ("a", "b")})
VAL = list(range(1600, 1800))
PATTERN = np.linspace(-1., 1., 200)*0.01      # shared per-trajectory pattern (mean zero)


def metric(d, *, ids=VAL, noise=None):
    """Ratio-of-sums block with value exactly d (denominators 1, numerators d + shared pattern)."""
    n = len(ids)
    num = d+PATTERN[:n]-PATTERN[:n].mean()
    if noise is not None:
        num = num+noise
    return dict(trajectory_ids=list(ids), numerator=num.tolist(), denominator=[1.]*n)


def write_run(root, name, *, role, seed, counts, values, system="toy", resp=None):
    """values: scene -> D for D_pos (both horizons); resp: scene -> D for D_resp (both horizons) where eligible."""
    scenes = {}
    for scene, d in values.items():
        block = {"D_pos_T8": metric(d), "D_pos_T16": metric(d*1.5)}
        if resp and scene in resp:
            block["D_resp_T8"] = metric(resp[scene], ids=VAL[:120])
            block["D_resp_T16"] = metric(resp[scene], ids=VAL[:120])
        scenes[scene] = block
    d = Path(root)/name
    d.mkdir(parents=True, exist_ok=True)
    (d/"lc_eval.json").write_text(json.dumps(dict(schema=lc.EVAL_SCHEMA, system=system, seed=seed, role=role,
                                                 scene_train_counts=counts, scenes=scenes)))
    return d/"lc_eval.json"


def curve(root, curves, *, seed2704=None, resp=None):
    """curves: scene -> (D_12.5, D_25, D_50, D_100) for D_pos_T8 (T16 is 1.5x)."""
    for k, f in enumerate(lc.FRACTIONS):
        c = int(f*1600)
        write_run(root, f"f{f}-s2703", role="curve", seed=2703, counts={"a": c, "b": c},
                  values={s: v[k] for s, v in curves.items()},
                  resp=None if resp is None else {s: v[k] for s, v in resp.items()})
    if seed2704 is not None:
        write_run(root, "f1.0-s2704", role="curve", seed=2704, counts={"a": 1600, "b": 1600}, values=seed2704,
                  resp=None if resp is None else {s: v[3] for s, v in resp.items()})


def decide(root):
    return lc.decide(lc.load_runs(root, TOY), "toy", TOY)


FLAT = (0.1, 0.1, 0.1, 0.1)


# ---------------------------------------------------------------- layout and subsets ----
def test_layout_matches_dataset_split_and_extension_numbering():
    spec = datasets.DatasetSpec("double_well", 2000)
    assert spec.split_range("train") == range(0, LAYOUT.base_train)
    assert spec.split_range("validation") == LAYOUT.validation and spec.split_range("test") == LAYOUT.test
    # v1.4 (physlaw/textbook.py train_ids): added training ids from 100000; 2000-3999 and 10000-40199 are reserved
    assert LAYOUT.extension_start == 100000
    assert lc.train_ids(3200, LAYOUT) == tuple(range(1600))+tuple(range(100000, 101600))
    toy = datasets.DatasetSpec("double_well", 8000)      # the same rule with extensions from 2000 (DATA8K numbering)
    assert tuple(toy.split_range("train"))[:3200] == lc.train_ids(3200, TOY)
    # LC2: the keys are the v1.4 catalog (physlaw/textbook.py), in textbook order, five Stage 1 systems, 18 scenes
    from po_jepa.physlaw import textbook
    for system, keys in LAYOUT.systems.items():
        rows = textbook.scenes_of(system)
        assert keys == tuple(r.generator if r.scene is None else f"{r.generator}/{r.scene}" for r in rows)
    assert tuple(LAYOUT.systems) == ("kinematics", "newton", "collisions", "rotation", "vibration")
    assert sum(len(v) for v in LAYOUT.systems.values()) == 18


def test_subsets_are_nested_prefixes_and_never_touch_validation_or_test():
    sizes = [200, 400, 800, 1600, 3200, 6400]
    sets = [lc.train_ids(c, LAYOUT) for c in sizes]
    for c, ids in zip(sizes, sets):
        assert len(ids) == c == len(set(ids))
        assert not set(ids) & set(range(1600, 2000))
    for small, large in zip(sets, sets[1:]):
        assert large[:len(small)] == small
    assert lc.train_ids(400, LAYOUT) == tuple(range(400))
    assert lc.train_id_ranges(6400, LAYOUT) == [[0, 1600], [100000, 104800]]
    assert lc.count_for(0.125, LAYOUT) == 200 and lc.count_for(4.0, LAYOUT) == 6400
    for bad in (100, 1000, 1601, 8000, 800.0):
        with pytest.raises(ValueError):
            lc.train_ids(bad, LAYOUT)


def test_training_numbers_for_people():
    assert lc.train_number_map(800, LAYOUT) == [dict(numbers=[1, 800], ids=[0, 800])]
    assert lc.train_number_map(3200, LAYOUT) == [dict(numbers=[1, 1600], ids=[0, 1600]),
                                                 dict(numbers=[1601, 3200], ids=[100000, 101600])]
    m = lc.subset_manifest("newton", {s: 6400 for s in LAYOUT.scenes("newton")}, LAYOUT)
    assert m["scenes"]["push_all_pucks"]["train_numbers"][-1] == dict(numbers=[1601, 6400], ids=[100000, 104800])


def test_subset_manifest_and_curve_counts():
    m = lc.subset_manifest("kinematics", lc.curve_counts("kinematics", 0.25, LAYOUT), LAYOUT)
    assert {r["count"] for r in m["scenes"].values()} == {400}
    assert m["scenes"]["projectile"]["ids_sha256"] == lc.ids_sha256(range(400))
    with pytest.raises(ValueError):
        lc.subset_manifest("kinematics", {"tilt_single_puck": 400}, LAYOUT)
    with pytest.raises(ValueError):
        lc.curve_counts("kinematics", 0.3, LAYOUT)


def test_layout_rejects_inconsistent_ranges():
    with pytest.raises(ValueError):
        lc.Layout(1600, range(1600, 1800), range(1800, 2000), 1900, {"x": ("a",)})
    with pytest.raises(ValueError):
        lc.Layout(1600, range(1500, 1800), range(1800, 2000), 2000, {"x": ("a",)})
    with pytest.raises(ValueError):
        lc.Layout(1600, range(1600, 1800), range(1800, 2000), 2000, {"x": ("a",), "y": ("a",)})
    for start in (100000.5, 100000.0, "100000", True):
        with pytest.raises(ValueError):
            lc.Layout(1600, range(1600, 1800), range(1800, 2000), start, {"x": ("a",)})


# ---------------------------------------------------------------- statistics ----
def test_bootstrap_se_matches_mean_standard_error_and_pairing():
    rng = np.random.default_rng(5)
    x = rng.normal(1., .2, 200)
    a = lc.MetricData(tuple(VAL), x, np.ones(200))
    b = lc.MetricData(tuple(VAL), np.zeros(200), np.ones(200))
    se = lc.bootstrap_se(a, b, population=VAL, key=("t",))
    assert se == pytest.approx(x.std(ddof=0)/np.sqrt(200), rel=0.08)
    assert lc.bootstrap_se(a, b, population=VAL, key=("t",)) == se                  # reproducible
    shifted = lc.MetricData(tuple(VAL), x+.3, np.ones(200))
    assert lc.bootstrap_se(shifted, a, population=VAL, key=("t",)) == pytest.approx(0., abs=1e-12)   # paired
    # ratio of sums, not mean of ratios: denominators weight the trajectories
    w = lc.MetricData(tuple(VAL[:2]), np.array([1., 1.]), np.array([1., 3.]))
    assert w.value == 0.5                         # mean of ratios would be 2/3
    with pytest.raises(ValueError):
        lc.bootstrap_se(a, lc.MetricData(tuple(VAL[1:]+[1600]), x, np.ones(200)), population=VAL, key=("t",))


def test_resp_bootstrap_resamples_all_validation_trajectories():
    """D_resp: only 50 of the 200 validation trajectories are eligible; the clusters are still the 200 trajectories
    (ineligible ones count 0/0), written out here as an explicit loop with the same generator."""
    rng = np.random.default_rng(9)
    ids = tuple(VAL[::4])
    na, nb, den = rng.uniform(.5, 1.5, 50), rng.uniform(.2, 1., 50), rng.uniform(.5, 2., 50)
    a, b = lc.MetricData(ids, na, den), lc.MetricData(ids, nb, den)
    se = lc.bootstrap_se(a, b, population=VAL, key=("r",), replicates=400)
    draws = np.random.default_rng(lc._rng_seed("r")).integers(0, 200, size=(400, 200))
    diffs = []
    for row in draws:
        sa = sb = sd = 0.
        for j in row:
            if j % 4 == 0:
                k = j//4
                sa, sb, sd = sa+na[k], sb+nb[k], sd+den[k]
        diffs.append(sa/sd-sb/sd)
    assert se == pytest.approx(np.std(diffs, ddof=1), rel=1e-12)
    eligible_only = lc.bootstrap_se(a, b, population=ids, key=("r",), replicates=400)
    assert abs(eligible_only-se) > 1e-4                     # resampling only the eligible ones is a different SE


def test_tolerance_terms():
    delta, terms = lc.tolerance(0.2, 0.004, 0.003)
    assert terms == dict(relative=pytest.approx(0.01), absolute=0.005, bootstrap=0.008, seed_gap=0.003)
    assert delta == pytest.approx(0.01)
    assert lc.tolerance(0.01, 0., None)[0] == 0.005
    assert lc.tolerance(0.01, 0., 0.02)[0] == 0.02
    assert lc.tolerance(0.01, 0.0125, None)[0] == 0.025


# ---------------------------------------------------------------- verdicts ----
def test_flat_scene_reduces_to_floor_and_improving_scene_adds(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": (0.5, 0.4, 0.3, 0.2)})
    out = decide(tmp_path)
    a, b = out["scenes"]["a"], out["scenes"]["b"]
    assert a["curve_verdict"] == "reduce" and a["reduce_fraction"] == 0.125 and a["decided_count"] == 200
    assert b["curve_verdict"] == "add" and b["add_metrics"] == ["D_pos_T8", "D_pos_T16"]
    assert b["status"] == "pending_add_run" and out["next_runs"] == [
        dict(role="add", seed=2703, scene_train_counts={"a": 1600, "b": 3200})]
    assert out["complete"] is False and out["seed_gap_term"] is False and "omitted" in out["seed_gap_note"]
    row = b["metrics"]["D_pos_T8"]
    assert row["delta"] == pytest.approx(0.01) and row["gain_50_100"] == pytest.approx(0.1)
    assert row["se_boot_50_100"] == pytest.approx(0., abs=1e-12)


def test_keep_between_half_delta_and_delta(tmp_path):
    # D_100 = 0.2 -> delta = max(0.01, 0.005) = 0.01 on T8; T16 is 1.5x: delta 0.015, gain 0.01125 in (0.0075, 0.015]
    curve(tmp_path, {"a": (0.3, 0.25, 0.2075, 0.2), "b": FLAT})
    a = decide(tmp_path)["scenes"]["a"]
    assert a["curve_verdict"] == "keep" and a["decided_count"] == 1600 and a["reduce_fraction"] == 1.0


def test_partial_reduction_needs_every_larger_fraction_within_half_delta(tmp_path):
    # T8: delta 0.01, limit 0.005; 25 % is 0.0045 above (ok), 12.5 % is 0.1 above (not ok); T16 scales the same way
    curve(tmp_path, {"a": (0.3, 0.2045, 0.204, 0.2), "b": FLAT})
    a = decide(tmp_path)["scenes"]["a"]
    assert a["curve_verdict"] == "reduce" and a["reduce_fraction"] == 0.25 and a["decided_count"] == 400
    # a fraction within the limit below a larger one outside it does not count (smallest f with ALL f' >= f)
    other = tmp_path/"other"
    curve(other, {"a": (0.2, 0.2, 0.2065, 0.2), "b": FLAT})
    a = decide(other)["scenes"]["a"]
    assert a["reduce_fraction"] == 1.0 and a["curve_verdict"] == "keep"


def test_add_threshold_is_strict_and_uses_absolute_floor(tmp_path):
    # tiny D: 5 % of D_100 is below 0.005, so the absolute term decides
    curve(tmp_path, {"a": (0.02, 0.02, 0.0149, 0.01), "b": (0.02, 0.02, 0.0151, 0.01)})
    out = decide(tmp_path)["scenes"]
    # T8 gains: a 0.0049 (no), b 0.0051 (yes); T16 gains are 1.5x: a 0.00735 > 0.005 -> add as well
    assert out["b"]["add_metrics"][0] == "D_pos_T8"
    assert out["a"]["add_metrics"] == ["D_pos_T16"]
    assert out["a"]["metrics"]["D_pos_T8"]["delta"] == 0.005


def test_worse_with_more_data_blocks_reduction(tmp_path):
    curve(tmp_path, {"a": (0.2, 0.2, 0.2, 0.22), "b": FLAT})
    a = decide(tmp_path)["scenes"]["a"]
    assert a["curve_verdict"] == "keep" and a["decided_count"] == 1600
    assert "worse_with_more_data" in a["flags"] and "reduction_blocked" in a["flags"]
    assert {(v["smaller"], v["larger"]) for v in a["non_monotone"] if v["metric"] == "D_pos_T8"} == {
        (0.125, 1.0), (0.25, 1.0), (0.5, 1.0)}


def test_seed_gap_widens_delta(tmp_path):
    curve(tmp_path, {"a": (0.5, 0.4, 0.3, 0.2), "b": FLAT}, seed2704={"a": 0.35, "b": 0.1})
    out = decide(tmp_path)
    a = out["scenes"]["a"]
    assert out["seed_gap_term"] is True and out["seed_gap_note"] is None
    assert a["metrics"]["D_pos_T8"]["delta_terms"]["seed_gap"] == pytest.approx(0.15)
    assert a["metrics"]["D_pos_T8"]["D100_seed2704"] == pytest.approx(0.35)
    # gain 0.1 <= delta 0.15 on T8; T16: gap 0.225, gain 0.15 -> no add; 50 % is 0.1 above (> 0.075): keep
    assert a["curve_verdict"] == "keep"


def test_bootstrap_noise_widens_delta(tmp_path):
    curve(tmp_path, {"a": (2.0, 1.5, 1.04, 1.0), "b": FLAT})
    noisy = np.random.default_rng(3).uniform(-0.9, 0.9, 200)      # sd about 0.52; numerators stay positive
    path = tmp_path/"f0.5-s2703"/"lc_eval.json"
    raw = json.loads(path.read_text())
    raw["scenes"]["a"]["D_pos_T8"] = metric(1.04, noise=noisy-noisy.mean())
    path.write_text(json.dumps(raw))
    row = decide(tmp_path)["scenes"]["a"]["metrics"]["D_pos_T8"]
    assert row["se_boot_50_100"] == pytest.approx(noisy.std()/np.sqrt(200), rel=0.15)
    assert row["delta"] == pytest.approx(2*row["se_boot_50_100"]) and row["gain_50_100"] < row["delta"]


def test_resp_metrics_where_eligible(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": FLAT}, resp={"b": (0.6, 0.5, 0.4, 0.3)})
    out = decide(tmp_path)["scenes"]
    assert set(out["a"]["metrics"]) == {"D_pos_T8", "D_pos_T16"}
    assert out["b"]["add_metrics"] == ["D_resp_T8", "D_resp_T16"] and out["b"]["curve_verdict"] == "add"


# ---------------------------------------------------------------- add steps and confirmation ----
def test_add_steps_double_until_no_gain_or_cap(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": (0.5, 0.4, 0.3, 0.2)})
    write_run(tmp_path, "add-3200", role="add", seed=2703, counts={"a": 1600, "b": 3200}, values={"a": 0.1, "b": 0.15})
    out = decide(tmp_path)
    assert out["next_runs"][0]["scene_train_counts"] == {"a": 1600, "b": 6400}
    write_run(tmp_path, "add-6400", role="add", seed=2703, counts={"a": 1600, "b": 6400}, values={"a": 0.1, "b": 0.1})
    out = decide(tmp_path)
    b = out["scenes"]["b"]
    assert b["decided_count"] == 6400 and "not_saturated_at_cap" in b["flags"]
    step = b["add_steps"][1]["metrics"]["D_pos_T8"]
    assert step["D_previous"] == pytest.approx(0.15) and step["delta"] == pytest.approx(0.005)
    assert out["next_runs"] == [dict(role="confirm", seed=2703, scene_train_counts={"a": 200, "b": 6400})]


def test_each_added_scene_gets_its_own_run(tmp_path):
    curve(tmp_path, {"a": (0.5, 0.4, 0.3, 0.2), "b": (0.5, 0.4, 0.3, 0.2)})
    assert decide(tmp_path)["next_runs"] == [
        dict(role="add", seed=2703, scene_train_counts={"a": 3200, "b": 1600}),
        dict(role="add", seed=2703, scene_train_counts={"a": 1600, "b": 3200})]
    write_run(tmp_path, "add-both", role="add", seed=2703, counts={"a": 3200, "b": 3200}, values={"a": .1, "b": .1})
    with pytest.raises(ValueError, match="exactly one scene"):
        decide(tmp_path)


def test_malformed_top_level_records_are_rejected(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": FLAT})
    path = tmp_path/"f0.5-s2703"/"lc_eval.json"
    good = json.loads(path.read_text())
    for bad in ([], None, dict(good, system=[]), dict(good, system=None)):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            decide(tmp_path)
    layout = tmp_path/"layout.json"
    for bad in ([], None, dict(TOY.as_dict(), systems=[]), dict(TOY.as_dict(), validation=None)):
        layout.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            lc.load_layout(layout)


def test_add_step_without_gain_stays_at_3200(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": (0.5, 0.4, 0.3, 0.2)})
    write_run(tmp_path, "add-3200", role="add", seed=2703, counts={"a": 1600, "b": 3200},
              values={"a": 0.1, "b": 0.195})
    b = decide(tmp_path)["scenes"]["b"]
    assert b["decided_count"] == 3200 and b["add_steps"][0]["improved_metrics"] == [] and not b["flags"]


def test_confirmation_pass_fail_and_count_check(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": (0.3, 0.2045, 0.204, 0.2)})
    assert decide(tmp_path)["next_runs"][0]["scene_train_counts"] == {"a": 200, "b": 400}
    write_run(tmp_path, "confirm", role="confirm", seed=2703, counts={"a": 200, "b": 400},
              values={"a": 0.104, "b": 0.215})
    out = decide(tmp_path)
    assert out["complete"] is True and out["next_runs"] == []
    a, b = out["scenes"]["a"], out["scenes"]["b"]
    assert a["confirmation"]["passed"] and a["final_count"] == 200
    # b: 0.215 - 0.2 = 0.015 > delta 0.01 -> back to the next larger tested size (800)
    assert b["confirmation"]["failed_metrics"] == ["D_pos_T8", "D_pos_T16"] and b["final_count"] == 800
    assert b["decided_count"] == 400 and b["status"] == "final"
    bad = tmp_path/"bad"
    curve(bad, {"a": FLAT, "b": FLAT})
    write_run(bad, "confirm", role="confirm", seed=2703, counts={"a": 200, "b": 400}, values={"a": 0.1, "b": 0.1})
    with pytest.raises(ValueError, match="differ from the decided counts"):
        decide(bad)


def test_confirmation_refused_while_add_pending(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": (0.5, 0.4, 0.3, 0.2)})
    write_run(tmp_path, "confirm", role="confirm", seed=2703, counts={"a": 200, "b": 3200}, values={"a": .1, "b": .1})
    with pytest.raises(ValueError, match="pending"):
        decide(tmp_path)


# ---------------------------------------------------------------- input checks ----
@pytest.mark.parametrize("edit, match", [
    (lambda r: r["scenes"]["a"]["D_pos_T8"].update(trajectory_ids=list(range(1599, 1799))), "outside"),
    (lambda r: r["scenes"]["a"].update(D_pos_T8=metric(0.1, ids=VAL[:150])), "every validation"),
    (lambda r: r["scenes"]["a"]["D_pos_T8"]["numerator"].__setitem__(0, float("nan")), "finite"),
    (lambda r: r["scenes"]["a"]["D_pos_T8"]["denominator"].__setitem__(0, -1.), "non-negative"),
    (lambda r: r["scenes"]["a"].pop("D_pos_T16"), "needs"),
    (lambda r: r["scenes"]["a"].update(D_resp_T8=metric(0.1)), "both horizons"),
    (lambda r: r.update(seed=2704), "seed"),
    (lambda r: r.update(seed=1703), "seed"),          # formal seeds 1703-1705 are never pre-run seeds
    (lambda r: r.update(scene_train_counts={"a": 800, "b": 400}), "same curve fraction"),
    (lambda r: r.update(scene_train_counts={"a": 1000, "b": 1000}), "tested sizes"),
    (lambda r: r.update(schema="lc-eval/0"), "schema"),
])
def test_invalid_eval_records_are_rejected(tmp_path, edit, match):
    curve(tmp_path, {"a": FLAT, "b": FLAT})
    path = tmp_path/"f0.5-s2703"/"lc_eval.json"
    raw = json.loads(path.read_text())
    edit(raw)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=match):
        decide(tmp_path)


def test_incomplete_or_duplicate_or_mismatched_runs_are_rejected(tmp_path):
    curve(tmp_path, {"a": FLAT, "b": FLAT})
    (tmp_path/"f0.25-s2703"/"lc_eval.json").unlink()
    with pytest.raises(ValueError, match="curve incomplete"):
        decide(tmp_path)
    dup = tmp_path/"dup"
    curve(dup, {"a": FLAT, "b": FLAT})
    write_run(dup, "again", role="curve", seed=2703, counts={"a": 800, "b": 800}, values={"a": .1, "b": .1})
    with pytest.raises(ValueError, match="two curve runs"):
        decide(dup)
    mis = tmp_path/"mis"
    curve(mis, {"a": FLAT, "b": FLAT}, resp={"b": FLAT})
    path = mis/"f0.5-s2703"/"lc_eval.json"
    raw = json.loads(path.read_text())
    for m in ("D_resp_T8", "D_resp_T16"):
        raw["scenes"]["b"][m] = metric(0.1, ids=VAL[:121])
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="other validation trajectories"):
        decide(mis)
    with pytest.raises(ValueError, match="unknown system"):
        lc.decide(lc.load_runs(tmp_path/"dup", TOY), "nope", TOY)


# ---------------------------------------------------------------- command-line tools ----
def _tool(name, *args):
    return subprocess.run([sys.executable, str(ROOT/"tools"/name), *map(str, args)], capture_output=True, text=True)


def test_command_line_tools(tmp_path):
    layout = tmp_path/"layout.json"
    layout.write_text(json.dumps(TOY.as_dict()))
    runs = tmp_path/"runs"
    curve(runs, {"a": FLAT, "b": (0.3, 0.2045, 0.204, 0.2)}, seed2704={"a": 0.1, "b": 0.2})
    res = _tool("lc_decide.py", "--system", "toy", "--runs", runs, "--layout", layout, "--out", tmp_path/"d.json")
    assert res.returncode == 3, res.stderr
    assert "next run: confirm" in res.stdout
    write_run(runs, "confirm", role="confirm", seed=2703, counts={"a": 200, "b": 400}, values={"a": 0.1, "b": 0.2})
    res = _tool("lc_decide.py", "--system", "toy", "--runs", runs, "--layout", layout, "--out", tmp_path/"d.json")
    assert res.returncode == 0, res.stderr
    assert json.loads((tmp_path/"d.json").read_text())["final_counts"] == {"a": 200, "b": 400}
    bad = _tool("lc_decide.py", "--system", "toy", "--runs", tmp_path/"empty", "--layout", layout,
                "--out", tmp_path/"x.json")
    assert bad.returncode == 2 and "invalid input" in bad.stderr
    (tmp_path/"nullrun"/"r").mkdir(parents=True)
    (tmp_path/"nullrun"/"r"/"lc_eval.json").write_text("null")
    bad = _tool("lc_decide.py", "--system", "toy", "--runs", tmp_path/"nullrun", "--layout", layout,
                "--out", tmp_path/"x.json")
    assert bad.returncode == 2 and "invalid input" in bad.stderr
    res = _tool("lc_subset.py", "--system", "newton", "--fraction", 0.125, "--out", tmp_path/"s.json")
    assert res.returncode == 0, res.stderr
    m = json.loads((tmp_path/"s.json").read_text())
    assert m["scenes"]["push_single_puck"]["id_ranges"] == [[0, 200]]
    res = _tool("lc_subset.py", "--system", "toy", "--layout", layout, "--counts", "a=200,b=6400",
                "--out", tmp_path/"s2.json")
    assert res.returncode == 0, res.stderr
    assert json.loads((tmp_path/"s2.json").read_text())["scenes"]["b"]["id_ranges"] == [[0, 1600], [2000, 6800]]
    pytest.importorskip("matplotlib")
    res = _tool("lc_plot.py", "--system", "toy", "--runs", runs, "--layout", layout, "--out", tmp_path/"c.png")
    assert res.returncode == 0, res.stderr
    assert (tmp_path/"c.png").stat().st_size > 10_000

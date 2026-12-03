"""tools/summarize_beyond_horizon.py: which reports count (validity, inventory), main route per model, PO-JEPA vs
baseline comparisons (synthetic reports)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/f"tools/{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


sm, bh = _load("summarize_beyond_horizon"), _load("beyond_horizon")
TEST, VAL = (36, 37, 38, 39), (32, 33, 34, 35)
PO, TF, AC = ("unit", "direct"), ("unit", "direct"), ("direct", "window8")
BOTH, ONLY_TEST = ("validation", "test"), ("test",)


def _report(condition, seed, routes, value, splits=BOTH, scene="double_well", **change):
    """value(route, split, tid, t) -> float or None."""
    rows = {s: [dict(trajectory_id=i, start_tick=0, errors={}, manifest_sha256=f"{i:064x}",
                     values={n: value(n.split(":")[0], s, i, float(n.split("=")[1])) for n in bh.value_names(routes)})
                for i in (VAL if s == "validation" else TEST)] for s in splits}
    r = dict(kind="beyond_horizon", status="passed", problems=[], condition=condition, seed=seed, dataset=f"{scene}-40",
             cache_identity=dict(encode_report_sha256="e"*64),
             definitions=dict(times=list(bh.TIMES), routes=list(routes), splits=list(splits)),
             counts=dict({s: 4 for s in splits}, limit=None), rows=rows, means={s: bh.means(rows[s], routes) for s in splits})
    r.update(change)
    return r


def _write(root, label, r, scene="double_well"):
    path = root/label/scene/f"seed{r['seed']}"/f"{r['condition']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r))
    return path


def po_value(route, split, tid, t):
    return .1*t if route == "direct" else .2+.01*t+.001*tid     # PO: direct better at small t, stepwise flat


def tf_value(seed):
    def value(route, split, tid, t):
        if route == "unit":                                     # validation prefers unit, test prefers direct at t = 32
            return .3+.02*t+(0. if split == "validation" else .1*(t == 32.))+.001*seed
        return .35+.02*t+.001*seed
    return value


# The small inventory of most tests: one PO-JEPA run, a two-seed Transformer, identity.
SMALL = {("c3-supp-be", "double_well", 1703, "po_jepa_full"): (PO, ONLY_TEST),
         ("c3-supp-tf", "double_well", 1703, "transformer_consistency"): (TF, BOTH),
         ("c3-supp-tf", "double_well", 1704, "transformer_consistency"): (TF, BOTH),
         ("c2-dyadic-zero", "double_well", 1703, "identity"): (("direct",), ONLY_TEST)}


def _small(res, skip=(), change=None):
    """Writes the SMALL inventory's reports; change: {key: fields to replace}."""
    for key, (routes, splits) in SMALL.items():
        label, scene, seed, condition = key
        if key in skip:
            continue
        value = po_value if condition == "po_jepa_full" else (lambda *a: .5) if condition == "identity" else tf_value(seed)
        _write(res, label, _report(condition, seed, routes, value, splits, **(change or {}).get(key, {})))


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(sm, "table_inventory", lambda: dict(SMALL))


def _run(res, out, *extra):
    return sm.main(["--results", str(res), "--output", str(out), *extra])


def test_main_route_rules():
    po = _report("po_jepa_full", 1703, PO, po_value, splits=ONLY_TEST)
    assert sm.main_route(po, 1.) == ("unit", "fixed: stepwise")                  # even though direct is better there
    tf = _report("transformer_consistency", 1703, TF, tf_value(1703))
    assert sm.main_route(tf, 32.) == ("unit", "lowest validation mean")
    ident = _report("identity", 1703, ("direct",), lambda *a: .5, splits=ONLY_TEST)
    assert sm.main_route(ident, 16.) == ("direct", "fixed: identity")
    ac = _report("vjepa2_ac", 1703, AC, lambda r, s, i, t: .4 if r == "direct" else .3)
    assert sm.main_route(ac, 8.) == ("direct", "only route") and sm.main_route(ac, 12.)[0] == "window8"
    failing = _report("vjepa2_ac", 1703, AC,
                      lambda r, s, i, t: None if (r == "window8" and s == "validation" and i == 33) else (.4 if r == "direct" else .3))
    assert sm.main_route(failing, 16.)[0] == "direct"                             # a route failing on validation is not eligible
    dead = _report("vjepa2_ac", 1703, AC, lambda r, s, i, t: None if s == "validation" and t > 8 else .4)
    assert sm.main_route(dead, 16.) == (None, "every route failed on validation")
    no_val = _report("transformer_consistency", 1703, TF, tf_value(1703), splits=ONLY_TEST)
    with pytest.raises(ValueError, match="no validation"):
        sm.main_route(no_val, 16.)
    with pytest.raises(ValueError, match="stepwise"):
        sm.main_route(_report("po_jepa_full", 1703, ("direct",), po_value, splits=ONLY_TEST), 16.)


def test_compare_by_hand():
    po, base = {1: 1., 2: 2., 3: None, 4: 1.}, {1: 2., 2: 1., 3: 1., 4: 2.}
    c = sm.compare(po, base, np.random.default_rng(0))
    assert (c["pairs"], c["failed_pairs"]) == (3, 1)
    assert c["po_mean"] == pytest.approx(4/3) and c["base_mean"] == pytest.approx(5/3)
    assert c["ratio"] == pytest.approx(4/5-1) and c["po_better_fraction"] == pytest.approx(2/3)
    assert c["ratio_ci95"][0] <= c["ratio"] <= c["ratio_ci95"][1]
    assert sm.compare({1: None}, {1: 1.}, np.random.default_rng(0)) == dict(pairs=0, failed_pairs=1)


def test_end_to_end(tmp_path, small):
    res, out = tmp_path/"res", tmp_path/"out"
    _small(res)
    assert _run(res, out) == 0
    s = json.loads((out/"summary.json").read_text())
    assert s["status"] == "complete" and s["inventory_checked"] is True
    assert [c["state"] for c in s["inventory"]] == ["ok"]*4 and len(s["models"]) == 4*len(bh.TIMES)
    tf32 = next(m for m in s["models"] if m["condition"] == "transformer_consistency" and m["seed"] == 1703 and m["T"] == 32.)
    assert (tf32["main_route"], tf32["test_best"]) == ("unit", "direct")                      # chosen on validation, not test
    assert tf32["main"] == pytest.approx(.3+.64+.1+1.703)
    c = next(c for c in s["comparisons"] if c["T"] == 32. and c["base"]["condition"] == "transformer_consistency")
    po = np.array([.2+.32+.001*i for i in TEST])
    base = np.array([.3+.64+.1+.001*(1703+1704)/2]*4)
    assert (c["base"]["seeds"], c["base"]["expected_seeds"]) == (2, 2) and c["base"]["routes"] == ["unit"] and c["pairs"] == 4
    assert c["ratio"] == pytest.approx(po.mean()/base.mean()-1) and c["po_better_fraction"] == 1.
    assert len(s["comparisons"]) == 2*len(bh.TIMES) and all("ratio" in c for c in s["comparisons"])   # PO vs TF, PO vs identity
    md = (out/"summary.md").read_text()
    assert "| double_well | 32 | c3-supp-be (1/1) | c3-supp-tf/transformer_consistency (2/2; unit) |" in md
    assert "All 4 expected reports (task table) are valid" in md and "INCOMPLETE" not in md and "NOT checked" not in md
    assert _run(res, out) == 0                                    # run again (run_jobs.py does): the old folder is kept
    assert (tmp_path/"out.previous1"/"summary.json").read_text() == (out/"summary.json").read_text()


def test_failed_report_never_enters_a_number(tmp_path, small):
    """Codex BH1 P1: a report whose own check failed (status failed) is listed and left out, and the three-seed mean it
    belonged to is not replaced by the remaining seeds."""
    res, out = tmp_path/"res", tmp_path/"out"
    bad = ("c3-supp-tf", "double_well", 1704, "transformer_consistency")
    _small(res, change={bad: dict(status="failed", problems=["24 values differ from the formal evaluation"])})
    assert _run(res, out) == 1
    s = json.loads((out/"summary.json").read_text())
    assert s["status"] == "incomplete"
    state = {(c["label"], c["seed"], c["condition"]): c for c in s["inventory"]}
    assert state[("c3-supp-tf", 1704, "transformer_consistency")]["state"] == "invalid"
    assert "24 values differ" in state[("c3-supp-tf", 1704, "transformer_consistency")]["reasons"][0]
    assert sum(c["state"] == "ok" for c in s["inventory"]) == 3
    assert not [m for m in s["models"] if m["seed"] == 1704] and len(s["models"]) == 3*len(bh.TIMES)
    tf = [c for c in s["comparisons"] if c["base"]["condition"] == "transformer_consistency"]
    assert len(tf) == len(bh.TIMES) and all("ratio" not in c and "pairs" not in c for c in tf)
    assert all("seed 1704 invalid" in c["skipped"] and (c["base"]["seeds"], c["base"]["expected_seeds"]) == (1, 2) for c in tf)
    assert all("ratio" in c for c in s["comparisons"] if c["base"]["condition"] == "identity")   # unaffected rows keep numbers
    md = (out/"summary.md").read_text()
    assert "**INCOMPLETE: 1 of 4 expected reports (task table) are missing or invalid." in md and "24 values differ" in md
    assert "| c3-supp-tf/transformer_consistency (1/2) | - | - | - | incomplete: c3-supp-tf/transformer_consistency: seed 1704 invalid |" in md


def test_missing_seed_is_reported_not_averaged_away(tmp_path, small):
    """Codex BH1 P2: a missing report leaves the comparison empty and the exit status 1."""
    res, out = tmp_path/"res", tmp_path/"out"
    _small(res, skip=[("c3-supp-tf", "double_well", 1703, "transformer_consistency")])
    assert _run(res, out) == 1
    s = json.loads((out/"summary.json").read_text())
    missing = [c for c in s["inventory"] if c["state"] == "missing"]
    assert [(c["label"], c["seed"], c["path"], c["reasons"]) for c in missing] == [("c3-supp-tf", 1703, None, ["no report"])]
    tf = [c for c in s["comparisons"] if c["base"]["condition"] == "transformer_consistency"]
    assert tf and all("seed 1703 missing" in c["skipped"] and "ratio" not in c for c in tf)
    res2, out2 = tmp_path/"res2", tmp_path/"out2"                 # the PO-JEPA side missing: nothing can be compared
    _small(res2, skip=[("c3-supp-be", "double_well", 1703, "po_jepa_full")])
    assert _run(res2, out2) == 1
    s = json.loads((out2/"summary.json").read_text())
    assert len(s["comparisons"]) == 2*len(bh.TIMES) and all("c3-supp-be/po_jepa_full: seed 1703 missing" in c["skipped"] for c in s["comparisons"])


def test_routes_and_splits_must_match_the_table(tmp_path, small):
    res = tmp_path/"res"
    _small(res, skip=[("c3-supp-tf", "double_well", 1704, "transformer_consistency")])
    _write(res, "c3-supp-tf", _report("transformer_consistency", 1704, ("direct",), tf_value(1704)))   # the unit route was left out
    cells, _ = sm.load_reports(res, SMALL)
    by = {c["key"]: c for c in cells}
    cell = by[("c3-supp-tf", "double_well", 1704, "transformer_consistency")]
    assert cell["state"] == "invalid" and "differ from the task table" in cell["reasons"][0]
    assert [c["state"] for c in cells].count("ok") == 3
    _write(res, "c3-supp-tf", _report("transformer_consistency", 1704, TF, tf_value(1704), splits=ONLY_TEST))
    cells, _ = sm.load_reports(res, SMALL)
    assert {c["key"]: c["state"] for c in cells}[("c3-supp-tf", "double_well", 1704, "transformer_consistency")] == "invalid"


def test_unexpected_report_and_inventory_none(tmp_path, small):
    res = tmp_path/"res"
    _small(res)
    _write(res, "c3-supp-tf", _report("transformer_consistency", 1705, TF, tf_value(1705)))
    with pytest.raises(SystemExit, match="not in the task table"):
        _run(res, tmp_path/"out")
    assert not (tmp_path/"out").exists()
    assert _run(res, tmp_path/"out", "--inventory", "none") == 0          # ad hoc: whatever is found, and the summary says so
    s = json.loads((tmp_path/"out"/"summary.json").read_text())
    assert s["inventory_checked"] is False and len(s["inventory"]) == 5
    assert "NOT checked" in (tmp_path/"out"/"summary.md").read_text()
    c = next(c for c in s["comparisons"] if c["T"] == 16. and c["base"]["condition"] == "transformer_consistency")
    assert (c["base"]["seeds"], c["base"]["expected_seeds"]) == (3, 3)
    _write(res, "c3-supp-tf", _report("transformer_consistency", 1705, TF, tf_value(1705), status="failed", problems=["x"]))
    assert _run(res, tmp_path/"out2", "--inventory", "none") == 1         # validity is checked without the table too
    s = json.loads((tmp_path/"out2"/"summary.json").read_text())
    assert [c["seed"] for c in s["inventory"] if c["state"] == "invalid"] == [1705]
    md = (tmp_path/"out2"/"summary.md").read_text()                       # Codex BH1-fix1 P3: said in the invalid case too
    assert "NOT checked" in md and "INCOMPLETE: 1 of 5 reports found are missing or invalid" in md and "expected reports" not in md


@pytest.mark.parametrize("exists", [True, False])
def test_no_report_at_all_still_writes_the_inventory(tmp_path, small, exists):
    """Codex BH1-fix1 P2: every line failed before writing (or the folder is not there): all cells missing, files written."""
    res, out = tmp_path/"res", tmp_path/"out"
    if exists:
        (res/"c3-supp-be"/"double_well"/"seed1703").mkdir(parents=True)
    assert _run(res, out) == 1
    s = json.loads((out/"summary.json").read_text())
    assert s["status"] == "incomplete" and [c["state"] for c in s["inventory"]] == ["missing"]*4
    assert s["models"] == [] and s["comparisons"] == [] and s["times"] == []
    md = (out/"summary.md").read_text()
    assert "**INCOMPLETE: 4 of 4 expected reports (task table) are missing or invalid." in md and md.count("- missing: ") == 4
    with pytest.raises(SystemExit, match="no beyond_horizon reports"):    # ad hoc use has nothing to list
        _run(res, tmp_path/"out2", "--inventory", "none")
    assert not (tmp_path/"out2").exists()


def test_the_task_table_inventory(tmp_path):
    """The default inventory is the task table's 28 cells; all present -> complete, one removed -> exit 1."""
    inventory = sm.table_inventory()
    assert len(inventory) == 28
    assert inventory[("c3-supp-be", "van_der_pol", 1703, "po_jepa_full")] == (PO, ONLY_TEST)
    assert inventory[("c3-supp-tf", "double_well", 1705, "transformer_consistency")] == (TF, BOTH)
    assert inventory[("v7.1", "advection_diffusion", 1703, "vjepa2_ac")] == (AC, BOTH)
    assert inventory[("c2-dyadic-zero", "double_well", 1703, "identity")] == (("direct",), ONLY_TEST)
    res = tmp_path/"res"
    for (label, scene, seed, condition), (routes, splits) in inventory.items():
        value = po_value if condition == "po_jepa_full" else (lambda r, s, i, t: .5+.01*t+.02*(r == "direct"))
        _write(res, label, _report(condition, seed, routes, value, splits, scene=scene), scene=scene)
    assert _run(res, tmp_path/"out") == 0
    s = json.loads((tmp_path/"out"/"summary.json").read_text())
    assert s["status"] == "complete" and len(s["models"]) == 28*len(bh.TIMES)
    # per scene: 2 PO-JEPA models x 4 other models (Transformer, AC-small, official AC, identity)
    assert len(s["comparisons"]) == 3*2*4*len(bh.TIMES) and all("ratio" in c for c in s["comparisons"])
    small_ac = next(c for c in s["comparisons"] if c["scene"] == "van_der_pol" and c["T"] == 24. and c["base"]["condition"] == "vjepa2_ac_small")
    assert small_ac["base"]["seeds"] == 3 and small_ac["base"]["routes"] == ["window8"]
    (res/"v7.1"/"van_der_pol"/"seed1704"/"vjepa2_ac_small.json").unlink()
    assert _run(res, tmp_path/"out") == 1
    s = json.loads((tmp_path/"out"/"summary.json").read_text())
    skipped = [c for c in s["comparisons"] if "skipped" in c]
    assert len(skipped) == 2*len(bh.TIMES) and {(c["scene"], c["base"]["condition"]) for c in skipped} == {("van_der_pol", "vjepa2_ac_small")}


@pytest.mark.parametrize("what", ["location", "limit", "trajectories", "manifest", "cache", "times", "empty"])
def test_load_reports_guards(tmp_path, what):
    res = tmp_path/"res"
    po = _report("po_jepa_full", 1703, ("unit",), po_value, splits=ONLY_TEST)
    other = _report("transformer_consistency", 1703, TF, tf_value(1703))
    if what == "location":
        path = _write(res, "x", po); path.rename(path.with_name("po_jepa_space_only.json"))
    elif what == "limit":
        _write(res, "x", dict(po, counts=dict(test=4, limit=2)))
    elif what == "trajectories":
        _write(res, "x", po)
        other["rows"]["test"] = other["rows"]["test"][:3]
        _write(res, "y", other)
    elif what == "manifest":
        _write(res, "x", po)
        other["rows"]["test"][2]["manifest_sha256"] = "f"*64
        _write(res, "y", other)
    elif what == "cache":
        _write(res, "x", po)
        _write(res, "y", dict(other, cache_identity=dict(encode_report_sha256="d"*64)))
    elif what == "times":
        _write(res, "x", po)
        _write(res, "y", dict(_report("identity", 1703, ("direct",), lambda *a: .5, splits=ONLY_TEST),
                              definitions=dict(times=[1.], routes=["direct"], splits=["test"])))
    else:
        res.mkdir()
    with pytest.raises(ValueError):
        sm.load_reports(res)


def test_scene_checks_ignore_invalid_reports_and_other_scenes(tmp_path):
    """A failed report with other trajectories is listed as invalid, not a reason to refuse; scenes are checked separately."""
    res = tmp_path/"res"
    _write(res, "x", _report("po_jepa_full", 1703, ("unit",), po_value, splits=ONLY_TEST))
    odd = _report("transformer_consistency", 1703, TF, tf_value(1703), status="failed", problems=["p"])
    odd["rows"]["test"] = odd["rows"]["test"][:3]
    _write(res, "y", odd)
    elsewhere = _report("identity", 1703, ("direct",), lambda *a: .5, splits=ONLY_TEST, scene="van_der_pol",
                        cache_identity=dict(encode_report_sha256="d"*64))
    _write(res, "z", elsewhere, scene="van_der_pol")
    cells, times = sm.load_reports(res)
    assert sorted(c["state"] for c in cells) == ["invalid", "ok", "ok"] and times == list(bh.TIMES)

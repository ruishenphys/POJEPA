"""Main results table (tools/main_table.py): main score and physical-quantity score side by side, reference rows.

Synthetic reports: every expected number is worked out by hand in the comments. One end-to-end test runs the real
action_check tool on the fake-encoder van_der_pol:40 cache (fixtures of test_act_action_check) and checks the physical
denominator against the probe applied to the raw start frames with numpy.
"""

import copy
import json
import os

import numpy as np
import pytest
import torch

from po_jepa.runtime import action_check, comparison, v7jobs
from test_act_action_check import (ReadsActions, _job, _loader, _tool, _val_probe, env, vdp_cache,  # noqa: F401
                                   vdp_truth)
from test_s25c_long_horizon import active, real  # noqa: F401

T = (1., 2., 4., 8.)
PROBE = dict(path="p", kind="mean", split="train", weight_sha256="a"*64, cv_r2=.9, cv_rmse=1., probe_json_sha256="b"*64,
             cache_identity=dict(encode_report_sha256="e"*64))


def _rows(identity, error, readout, floor, real=None, trajectories=(7, 8)):
    """Two windows per duration (one per trajectory). identity/error/readout/floor: {T: (window 1, window 2)}."""
    rows = []
    for tid_index, tid in enumerate(trajectories):
        for t in T:
            values = {"identity": identity[t][tid_index], "error:main": error[t][tid_index], "error:real": 3.*error[t][tid_index],   # real is not what is scored
                      "floor": floor[t][tid_index], "readout:real": (real or readout)[t][tid_index]}
            if readout is not None:
                values["readout:main"] = readout[t][tid_index]
            rows.append(dict(trajectory_id=tid, donor_id=9, start_tick=0, duration_cycles=t, values=values))
    return rows


def _report(condition, rows, seed=None, updates=None, check=True, **extra):
    by_duration = {f"{t:g}": dict(windows=sum(r["duration_cycles"] == t for r in rows)) for t in T}
    r = dict(kind="action_check", dataset="van_der_pol-40", split="test", limit=None, units="px", condition=condition,
             seed=seed, updates=updates, variant={}, truth_sha256="c"*64, probe=dict(PROBE), readout_note="note",
             overall=dict(relative_shift_main=0.), by_duration=by_duration, rows=rows,
             evaluation_check=None if condition.startswith("reference:") or check is None else dict(agrees=check))
    r.update(extra)
    return r


SAME = {t: (1., 1.) for t in T}
IDENTITY = {1.: (.2, .4), 2.: (.4, .6), 4.: (.5, .5), 8.: (1., 1.)}          # means .3 .5 .5 1
FLOOR = {t: (.5, 1.5) for t in T}                                             # mean 1


def _identity_report():
    # copy the start frame: error = identity; readout means 4, 8, 10, 20
    readout = {1.: (3., 5.), 2.: (6., 10.), 4.: (10., 10.), 8.: (20., 20.)}
    return _report("reference:identity", _rows(IDENTITY, IDENTITY, readout, FLOOR))


def _model_report(seed, scale=1.):
    # error means .15 .25 .4 .5 -> gains .5 .5 .2 .5 (score .425); readout means 2, 4, 5, 10 (x scale)
    error = {1.: (.1, .2), 2.: (.2, .3), 4.: (.4, .4), 8.: (.5, .5)}
    readout = {1.: (1.*scale, 3.*scale), 2.: (4.*scale, 4.*scale), 4.: (5.*scale, 5.*scale), 8.: (10.*scale, 10.*scale)}
    return _report("po_jepa_full", _rows(IDENTITY, error, readout, FLOOR), seed=seed, updates=10000)


def _write(folder, reports):
    folder.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(reports):
        (folder/f"{i}-{r['condition'].replace(':', '_')}.json").write_text(json.dumps(r))
    return folder


def test_scores_by_hand(tmp_path):
    tool = _tool("main_table")
    mean_frame = _report("reference:mean_frame", _rows(IDENTITY, {t: (.6, .6) for t in T}, {t: (50., 50.) for t in T}, FLOOR))
    inputs = _write(tmp_path/"in", [_model_report(1703), _model_report(1704, scale=2.), _identity_report(), mean_frame])
    (tmp_path/"in"/"other.json").write_text(json.dumps(dict(kind="summary")))            # ignored: not an action_check report
    assert tool.main(["--inputs", str(inputs), "--output", str(tmp_path/"out")]) == 0
    t = json.loads((tmp_path/"out"/"main_table.json").read_text())["tables"]["van_der_pol-40"]
    assert t["windows"] == 8 and t["units"] == "px"
    assert t["identity_distance"] == pytest.approx({"1": .3, "2": .5, "4": .5, "8": 1.})
    assert t["copy_readout"] == pytest.approx({"1": 4., "2": 8., "4": 10., "8": 20.})
    names = [r["condition"] for r in t["rows"]]
    assert names == ["reference:identity", "reference:mean_frame", "po_jepa_full"]          # references first, two seeds merged
    ident, mean, model = t["rows"]
    assert ident["main_score"] == 0. and ident["physical_score"] == 0.
    # mean frame: gains 1 - .6/.3 = -1, 1 - .6/.5 = -.2, -.2, 1 - .6 = .4 -> score -.25; physical 1 - 50/(4, 8, 10, 20)
    assert mean["main_gain"] == pytest.approx({"1": -1., "2": -.2, "4": -.2, "8": .4})
    assert mean["main_score"] == pytest.approx(-.25)
    assert mean["physical_gain"] == pytest.approx({"1": -11.5, "2": -5.25, "4": -4., "8": -1.5})
    assert model["seeds"] == [1703, 1704] and model["count"] == 2 and model["updates"] == 10000
    assert model["main_gain"] == pytest.approx({"1": .5, "2": .5, "4": .2, "8": .5}) and model["main_score"] == pytest.approx(.425)
    assert model["main_score_seed_sd"] == pytest.approx(0.)
    # seed 1703: readout 2, 4, 5, 10 -> pgain .5 .5 .5 .5; seed 1704: 4, 8, 10, 20 -> 0 0 0 0; mean .25 each
    assert model["physical_error"] == pytest.approx({"1": 3., "2": 6., "4": 7.5, "8": 15.})
    assert model["physical_gain"] == pytest.approx({d: .25 for d in ("1", "2", "4", "8")}) and model["physical_score"] == pytest.approx(.25)
    per = {x["seed"]: x for x in model["per_input"]}
    assert per[1703]["physical_score"] == pytest.approx(.5) and per[1704]["physical_score"] == pytest.approx(0.)
    assert per[1703]["readout_source"] == "main" and per[1703]["check"] == "ok"
    # probe floor: mean 1 everywhere -> pgain 1 - 1/(4, 8, 10, 20)
    f = t["probe_floor"]
    assert f["error"] == pytest.approx({d: 1. for d in ("1", "2", "4", "8")})
    assert f["physical_gain"] == pytest.approx({"1": .75, "2": .875, "4": .9, "8": .95})
    assert f["physical_score"] == pytest.approx((.75+.875+.9+.95)/4)
    assert t["problems"] == []
    md = (tmp_path/"out"/"MAIN_TABLE.md").read_text()
    assert "| 不动（复制起点帧） |" in md and "| 平均画面（训练集 LN 平均帧，不看输入） |" in md and "| 探针读真实未来帧（参照，不是下界） |" in md
    assert "| po_jepa_full @10000 | 1703,1704 | 42.5 | 0.0 | 50.0 | 50.0 | 20.0 | 50.0 | 25.0 |" in md
    with pytest.raises(SystemExit, match="not overwriting"):
        tool.main(["--inputs", str(inputs), "--output", str(tmp_path/"out")])


def test_physical_score_reads_main_not_real(tmp_path):
    """readout:main is the main evaluation's prediction; a report that has it never falls back to readout:real."""
    tool = _tool("main_table")
    m = _model_report(1703)
    for row in m["rows"]:
        row["values"]["readout:real"] = 1000.
    t = tool.build([(tmp_path/"a", m), (tmp_path/"b", _identity_report())])["van_der_pol-40"]
    assert t["rows"][1]["physical_score"] == pytest.approx(.5)
    # an old report without readout:main uses readout:real and says so
    old = _model_report(1703)
    for row in old["rows"]:
        row["values"]["readout:real"] = row["values"].pop("readout:main")*2.
    t = tool.build([(tmp_path/"a", old), (tmp_path/"b", _identity_report())])["van_der_pol-40"]
    assert t["rows"][1]["readout_source"] == ["real"] and t["rows"][1]["physical_score"] == pytest.approx(0.)
    assert any("readout:real" in p for p in t["problems"])
    assert "读出来自 real" in tool.markdown({"x": t})


def test_duplicate_seed_is_refused(tmp_path):
    """Codex MT1 P1: one seed found twice (e.g. a report and an archived copy) must not count twice."""
    tool = _tool("main_table")
    reports = [(tmp_path/"a", _model_report(1703)), (tmp_path/"b", _model_report(1704, scale=2.)),
               (tmp_path/"copy", _model_report(1703)), (tmp_path/"i", _identity_report())]
    with pytest.raises(SystemExit, match="more than one input for one seed"):
        tool.build(reports)
    other_updates = _model_report(1703); other_updates["updates"] = 20000        # another line: allowed
    t = tool.build([reports[0], (tmp_path/"u", other_updates), reports[3]])["van_der_pol-40"]
    assert [r["updates"] for r in t["rows"] if r["kind"] == "model"] == [10000, 20000]
    mean = _report("reference:mean_frame", _rows(IDENTITY, IDENTITY, {t: (1., 1.) for t in T}, FLOOR))
    with pytest.raises(SystemExit, match="more than one input for one seed"):
        tool.build([reports[3], (tmp_path/"m1", mean), (tmp_path/"m2", copy.deepcopy(mean))])


def test_zero_denominator_is_said(tmp_path):
    """Codex MT1 P3: a zero copy-start readout gives no gain, is listed in problems and shown as 0 分母, no epsilon."""
    tool = _tool("main_table")
    ident = _identity_report()
    for row in ident["rows"]:
        if row["duration_cycles"] == 2.:
            row["values"]["readout:main"] = 0.
    t = tool.build([(tmp_path/"m", _model_report(1703)), (tmp_path/"i", ident)])["van_der_pol-40"]
    model = t["rows"][1]
    assert model["physical_gain"]["2"] is None and model["physical_score"] is None and model["physical_gain"]["1"] == pytest.approx(.5)
    assert any("T=2" in p and "is 0" in p for p in t["problems"])
    assert "0 分母" in tool.markdown({"x": t})


def test_reference_names():
    tool = _tool("main_table")
    assert tool.reference_name("reference:dmd_noact_r256") == "线性外推（不看动作），秩 256"
    assert tool.reference_name("reference:dmdS_r64") == "线性外推（看动作，按列标准化），秩 64"
    assert tool.reference_name("reference:dmd_r16") == "线性外推（看动作），秩 16"
    assert tool.reference_name("reference:identity") == "不动（复制起点帧）"
    assert tool.reference_name("reference:something") == "something"


def test_checks_and_flags(tmp_path):
    tool = _tool("main_table")
    good = [(tmp_path/"m", _model_report(1703)), (tmp_path/"i", _identity_report())]

    def refuse(change, match):
        reports = copy.deepcopy(good)
        change(reports[0][1])
        with pytest.raises(SystemExit, match=match):
            tool.build(reports)
    refuse(lambda r: r.update(split="validation"), "test-split")
    refuse(lambda r: r.update(limit=10), "trial")
    refuse(lambda r: r.update(probe=None), "without --probe")
    refuse(lambda r: r["probe"].update(weight_sha256="f"*64), "probe")
    refuse(lambda r: r.update(truth_sha256="f"*64), "truth file")
    refuse(lambda r: r.update(units="field_l2"), "units")
    refuse(lambda r: r["rows"].pop(), "windows")
    refuse(lambda r: r["rows"][0].update(trajectory_id=99), "windows")
    refuse(lambda r: r["rows"][3]["values"].update(identity=r["rows"][3]["values"]["identity"]+1e-5), "identity distance")
    refuse(lambda r: r["rows"][3]["values"].update(floor=r["rows"][3]["values"]["floor"]+1e-6), "probe floor")
    refuse(lambda r: r["by_duration"].pop("8"), "duration 8")
    refuse(lambda r: r.update(rows=r["rows"]+r["rows"][:1]), "repeated|windows")
    # Codex MT1 P2: provenance must be present and a SHA-256, not just equal; the probe must be a train-split probe
    for drop in ("truth_sha256",):
        refuse(lambda r: r.pop(drop), "truth_sha256 is missing")
    refuse(lambda r: r["probe"].pop("weight_sha256"), "weight_sha256 is missing")
    refuse(lambda r: r["probe"].update(probe_json_sha256="B"*64), "probe_json_sha256 is missing or not")
    refuse(lambda r: r.update(truth_sha256="c"*63), "not a SHA-256")
    refuse(lambda r: r["probe"].update(split="validation"), "train-split probe")
    refuse(lambda r: r["probe"].pop("split"), "train-split probe")
    for row in good[0][1]["rows"]:
        row["values"].pop("readout:real")
    flagged = tool.build(good)["van_der_pol-40"]                                   # readout:main alone is enough
    assert flagged["rows"][1]["physical_score"] == pytest.approx(.5)
    two = [(tmp_path/"i", _identity_report()), (tmp_path/"j", _identity_report())]
    with pytest.raises(SystemExit, match="more than one"):
        tool.build(two)
    # no identity reference: main score still there, physical score not computed, and said so
    t = tool.build([(tmp_path/"m", _model_report(1703))])["van_der_pol-40"]
    assert t["rows"][0]["main_score"] == pytest.approx(.425) and t["rows"][0]["physical_score"] is None
    assert any("denominator" in p for p in t["problems"]) and t["probe_floor"]["physical_score"] is None
    # a run whose error:main does not match the stored evaluation, or that has none, is marked
    bad, none = _model_report(1703), _model_report(1704)
    bad["evaluation_check"] = dict(agrees=False); none["evaluation_check"] = None
    t = tool.build([(tmp_path/"m", bad), (tmp_path/"n", none), (tmp_path/"i", _identity_report())])["van_der_pol-40"]
    assert t["rows"][1]["check"] == ["DIFFERS", "no stored evaluation"] and len(t["problems"]) == 2
    md = tool.markdown({"van_der_pol-40": t})
    assert "⚠ DIFFERS, no stored evaluation" in md
    # datasets are tabled separately
    other = copy.deepcopy(_identity_report()); other.update(dataset="double_well-40", truth_sha256="d"*64)
    assert set(tool.build([*good, (tmp_path/"o", other)])) == {"van_der_pol-40", "double_well-40"}
    (tmp_path/"empty").mkdir()
    with pytest.raises(SystemExit, match="no action_check report"):
        tool.main(["--inputs", str(tmp_path/"empty"), "--output", str(tmp_path/"o2")])
    (tmp_path/"x.json").write_text(json.dumps(dict(kind="state_baseline")))
    with pytest.raises(SystemExit, match="not an action_check report"):
        tool.main(["--inputs", str(tmp_path/"x.json"), "--output", str(tmp_path/"o3")])


class CopyStart(torch.nn.Module):
    def forward(self, raw, controls, duration, grid):
        return raw.clone()


def test_end_to_end_on_the_action_check_tool(vdp_cache, vdp_truth, real, env, tmp_path, monkeypatch):
    """A real action_check run and a copy-start reference in the same format: the table's denominators are d(z, z*) and
    ||R(z) - y|| recomputed with numpy, and the model's physical error is its readout:main."""
    check = _tool("action_check")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(.5), loss))
    probe = _val_probe(vdp_cache, tmp_path/"probe", (0, 6, 12, 18, 24, 30), "train")
    out = tmp_path/"reports"
    check.main(["run", "--job", str(_job(tmp_path)), "--features", str(vdp_cache), "--device", "cpu", "--split", "test",
                "--truth", str(vdp_truth["test"]), "--probe", str(tmp_path/"probe"), "--output", str(out/"model.json")])
    model = json.loads((out/"model.json").read_text())
    truth = json.loads(vdp_truth["test"].read_text())
    rows = check.evaluate(CopyStart(), loss, vdp_cache, "test", truth, probe, "cpu")
    reference = dict(model, condition="reference:identity", job_dir=None, seed=None, updates=None, best=None,
                     evaluation_check=None, rows=rows, **action_check.report_groups(rows))
    (out/"identity.json").write_text(json.dumps(reference))
    tool = _tool("main_table")
    tool.main(["--inputs", str(out), "--output", str(tmp_path/"table")])
    t = json.loads((tmp_path/"table"/"main_table.json").read_text())["tables"]["van_der_pol-40"]
    # the fake job has no stored test evaluation to check error:main against: the only problem, and it is said
    assert t["windows"] == 80 and len(t["problems"]) == 1 and "no stored test evaluation" in t["problems"][0]
    by_t = {}
    for w in truth["windows"]:
        tid, s, d = w["trajectory_id"], w["start_tick"], int(w["duration_cycles"])
        raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
        read = probe(torch.from_numpy(raw[s])[None])[0]
        by_t.setdefault(f"{d}", []).append(np.linalg.norm(read-np.asarray(w["y"]["real"])))
    assert t["copy_readout"] == pytest.approx({d: float(np.mean(v)) for d, v in by_t.items()}, rel=1e-5)
    line = [r for r in t["rows"] if r["condition"] == "po_jepa_full"][0]
    for d in ("1", "2", "4", "8"):
        s = model["by_duration"][d]
        assert line["main_gain"][d] == pytest.approx(s["gain:main"], rel=1e-12)
        assert line["physical_error"][d] == pytest.approx(s["readout_mean:main"], rel=1e-12)
        assert line["physical_gain"][d] == pytest.approx(1.-s["readout_mean:main"]/t["copy_readout"][d], rel=1e-12)
        assert t["probe_floor"]["error"][d] == pytest.approx(s["floor_mean"], rel=1e-12)
    assert line["readout_source"] == ["main"] and line["check"] == ["no stored evaluation"]

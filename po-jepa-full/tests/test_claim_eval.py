"""CLAIM evaluation (tools/claim_eval.py): distance bins of the main score and the directional state readout.

Cache fixture: the van_der_pol:40 fake-encoder cache of test_act_action_check (test trajectories 36-39, five starts).
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from po_jepa import geometry, systems
from po_jepa.runtime import comparison, evaluation, state_readout, v7jobs
from test_act_action_check import (VDP, ReadsActions, _d, _job, _loader, _tool, _val_probe, env, vdp_cache,  # noqa: F401
                                   vdp_truth)
from test_s25c_long_horizon import active, real  # noqa: F401


def test_token_geometry_by_hand():
    tool = _tool("claim_eval")
    c = tool.token_centres()
    assert c.shape == (256, 2) and tuple(c[0]) == (8., 8.) and tuple(c[1]) == (24., 8.) and tuple(c[16]) == (8., 24.)
    # ball at the frame centre (y = 0): the four central tokens are 0.5 token away (diagonal sqrt(.5))
    d = tool.token_distance(np.zeros(2), np.zeros(2))
    assert d[7*16+7] == pytest.approx(math.sqrt(.5)) and d[8*16+8] == pytest.approx(math.sqrt(.5))
    # y0 moves the ball right (column), y1 up (row decreases): token (r=2, c=10) centre (168, 40)
    y = np.array([168.-128., 128.-40.])
    assert tool.ball_pixel(y) == (168., 40.)
    d = tool.token_distance(y, np.zeros(2))
    assert d[2*16+10] == 0. and d[7*16+7] == pytest.approx(math.sqrt(.5))     # min over start and end ball
    m = tool.bin_masks(np.array([0., 1.99, 2., 3.99, 4., 9.]))
    assert m["near"].tolist() == [1, 1, 0, 0, 0, 0] and m["mid"].tolist() == [0, 0, 1, 1, 0, 0] and m["far"].tolist() == [0, 0, 0, 0, 1, 1]
    full = tool.bin_masks(tool.token_distance(np.array([30., -50.]), np.array([-60., 20.])))
    assert sum(v.astype(int) for v in full.values()).tolist() == [1]*256


def test_ball_pixel_is_the_rendered_spot(active):
    """The readout target of a frame puts the ball on the brightest pixel the renderer drew (double_well and VdP)."""
    tool = _tool("claim_eval")
    from po_jepa import datasets
    for scene in ("double_well:40", "van_der_pol:40"):
        active(datasets.parse(scene))
        system = systems.get()
        states, frames = system.frames(36)
        for k in (0, 17, 32):
            y = state_readout.target(system.name, states[k], {})
            col, row = tool.ball_pixel(y)
            f = frames[k].astype(np.float64).sum(-1)
            r, c = np.unravel_index(np.argmax(f), f.shape)
            assert abs((c+.5)-col) <= 1. and abs((r+.5)-row) <= 1.


def test_per_token_matches_jepa_distance(active):
    tool = _tool("claim_eval")
    loss = comparison.build_condition("identity", "cpu")[1]
    g = torch.Generator().manual_seed(0)
    p, y = torch.randn(1, 256, 32, generator=g), torch.randn(1, 256, 32, generator=g)*2+1
    e = tool.per_token(p, y, loss)
    assert e.shape == (256,) and e.mean() == pytest.approx(_d(p[0].numpy(), y[0].numpy()), rel=1e-6)
    assert e[5] == pytest.approx(_d(p[0, 5:6].numpy(), y[0, 5:6].numpy()), rel=1e-6)


def _report(sums, identity):
    """A minimal run summary from {T: {kind: {bin: S}}} (identity sums given separately)."""
    tool = _tool("claim_eval")
    by_t = {}
    for t, s in sums.items():
        total = sum(identity[t].values())
        by_t[t] = dict(sums=dict(identity=identity[t], **s), identity_total=total,
                       gain={k: 1-sum(s[k].values())/total for k in s})
    score = {k: 100*np.mean([by_t[t]["gain"][k] for t in by_t]) for k in ("direct",)}
    return dict(by_duration=by_t, overall=dict(score=score)), tool


def test_contributions_add_up_and_by_hand():
    identity = {"1": dict(near=4., mid=3., far=3.), "2": dict(near=6., mid=2., far=2.)}
    a, tool = _report({"1": dict(direct=dict(near=1., mid=2., far=1.)), "2": dict(direct=dict(near=2., mid=1., far=1.))}, identity)
    b, _ = _report({"1": dict(direct=dict(near=1., mid=2., far=3.)), "2": dict(direct=dict(near=3., mid=1., far=1.))}, identity)
    c = tool.contributions(a, b)
    # c_b(A, B) = 100 mean_T (S_b(B) - S_b(A)) / I_T: far (2/10 + 0)/2 = .1 -> 10; near (0 + 1/10)/2 -> 5; mid 0
    assert c == pytest.approx(dict(near=5., mid=0., far=10.))
    assert sum(c.values()) == pytest.approx(a["overall"]["score"]["direct"]-b["overall"]["score"]["direct"])


def test_contributions_unequal_denominators_by_hand():
    """Codex CLAIM1b P3-1: identity totals differ between T; the mean over T weights each T equally."""
    identity = {"1": dict(near=2., mid=1., far=1.), "2": dict(near=10., mid=5., far=5.)}       # I = 4 and 20
    a, tool = _report({"1": dict(direct=dict(near=1., mid=1., far=1.)), "2": dict(direct=dict(near=5., mid=5., far=5.))}, identity)
    b, _ = _report({"1": dict(direct=dict(near=1., mid=1., far=2.)), "2": dict(direct=dict(near=5., mid=5., far=7.))}, identity)
    c = tool.contributions(a, b)
    # far: ((2-1)/4 + (7-5)/20)/2 = (.25 + .1)/2 = .175 -> 17.5 points (pooled over T it would be 3/24 -> 12.5)
    assert c == pytest.approx(dict(near=0., mid=0., far=17.5))
    assert a["overall"]["score"]["direct"]-b["overall"]["score"]["direct"] == pytest.approx(17.5)


def _fake(by_t, score, near, readout=None, linear=None):
    out = dict(overall=dict(score=dict(direct=score), bin_score=dict(direct=dict(near=near, mid=0., far=0.))), by_duration={})
    for t, s in by_t.items():
        out["by_duration"][t] = dict(sums=dict(direct=s), identity_total=10.)
        if readout is not None:
            out["by_duration"][t]["readout_rms"] = readout[t]
            out["by_duration"][t]["reference_rms"] = dict(linear=linear[t])
    return out


def test_checks_logic():
    tool = _tool("claim_eval")
    times = ("1", "2", "4", "8")
    # method loses 2 points (score 10 vs 12), all of it in the far bin; near bin within the margin
    m = _fake({t: dict(near=1., mid=1., far=1.2) for t in times}, 10., 5.)
    t = _fake({t: dict(near=1., mid=1., far=1.) for t in times}, 12., 5.4)
    r = tool.checks(dict(lf=m, tf=t), "lf", "tf")["C4"]
    assert r["contributions"]["far"] == pytest.approx(2.) and r["far_share"] == pytest.approx(1.) and r["passed"]
    t2 = _fake({t: dict(near=1., mid=1., far=1.) for t in times}, 12., 5.6)        # near bin: method 0.6 below TF
    assert tool.checks(dict(lf=m, tf=t2), "lf", "tf")["C4"]["near_ok"] is False
    # 2 points, only 1.2 of them far -> share 0.6 < 0.7
    m3 = _fake({t: dict(near=1.08, mid=1., far=1.12) for t in times}, 10., 5.)
    r3 = tool.checks(dict(lf=m3, tf=t), "lf", "tf")["C4"]
    assert r3["far_share"] == pytest.approx(.6) and r3["passed"] is False
    # equality at both C4 thresholds passes: far share exactly 0.70 (1.4 of 2 points) and near exactly TF - 0.5
    m_eq = _fake({t: dict(near=1.06, mid=1., far=1.14) for t in times}, 10., 5.)
    t_eq = _fake({t: dict(near=1., mid=1., far=1.) for t in times}, 12., 5.5)
    r_eq = tool.checks(dict(lf=m_eq, tf=t_eq), "lf", "tf")["C4"]
    assert r_eq["far_share"] == pytest.approx(.7) and r_eq["near_ok"] and r_eq["passed"]
    # TF does not lead: no verdict
    assert tool.checks(dict(lf=t, tf=m), "lf", "tf")["C4"]["passed"] is None
    assert tool.checks(dict(lf=m), "lf", None) == dict(pending="no TF run given")
    # C3: relative (main) and absolute (secondary) readout checks
    def c3(m_read, t_read, c_read=None):
        r = dict(lf=_fake({t_: dict(near=1., mid=1., far=1.) for t_ in times}, 10., 5., m_read, lin),
                 tf=_fake({t_: dict(near=1., mid=1., far=1.) for t_ in times}, 12., 5., t_read, lin))
        if c_read is not None:
            r["nc"] = _fake({t_: dict(near=1., mid=1., far=1.) for t_ in times}, 11., 5., c_read, lin)
        return tool.checks(r, "lf", "tf", ("nc",) if c_read is not None else ())["C3"]
    lin = {t_: 1.5 for t_ in times}
    good = {t_: dict(direct=1., rollout=1., stay=2., coarse=1.1, direct_linear_subset=1.) for t_ in times}
    tf_read = {t_: dict(good[t_], rollout=1.2) for t_ in times}
    r = c3(good, tf_read)
    assert r["passed"] and r["absolute"]["passed"] and r["absolute"]["coarse_ratio"] == pytest.approx(1.1)
    assert set(r["relative"]) == {"tf"}
    # rollout must be strictly better at T = 2, 4, 8 (T = 1 is the direct prediction and is not judged)
    assert c3(good, {t_: dict(tf_read[t_], rollout=1. if t_ == "1" else 1.2) for t_ in times})["passed"]
    assert c3(good, {t_: dict(tf_read[t_], rollout=1. if t_ == "8" else 1.2) for t_ in times})["passed"] is False
    worse = {t_: dict(good[t_], direct=1.5 if t_ == "8" else 1.) for t_ in times}
    r2 = c3(worse, tf_read)
    assert r2["relative"]["tf"]["direct_not_worse_at_4_8"] is False and r2["passed"] is False
    assert r2["absolute"]["below_stay_and_linear"] is True
    assert c3({t_: dict(good[t_], direct=1.5 if t_ == "2" else 1.) for t_ in times}, tf_read)["passed"]   # T=2 not judged
    above_linear = {t_: dict(good[t_], direct_linear_subset=1.6) for t_ in times}
    r3 = c3(above_linear, tf_read)
    assert r3["absolute"]["below_stay_and_linear"] is False and r3["passed"]          # absolute is secondary
    r4 = c3({t_: dict(good[t_], coarse=1.3) for t_ in times}, tf_read)
    assert r4["absolute"]["coarse_ok"] is False and r4["passed"]
    # a no-consistency control that is better than LF fails the relative check
    r5 = c3(good, tf_read, {t_: dict(good[t_], direct=.9) for t_ in times})
    assert r5["relative"]["tf"]["passed"] and r5["relative"]["nc"]["passed"] is False and r5["passed"] is False
    assert c3(good, tf_read, tf_read)["passed"]


def _stored(job, condition, rows):
    folder = job/"run"/"job"/"evaluation"/condition/"rows"; folder.mkdir(parents=True, exist_ok=True)
    for i, (key, grid, values) in enumerate(rows):
        tid, start, t = key
        (folder/f"{i:05d}.json").write_text(json.dumps(dict(status="ok", query=dict(
            trajectory_id=tid, start_tick=start, duration_cycles=float(t), grid_size=grid, kind="point"), values=values)))


def _expected(model, window, loss):
    from po_jepa.runtime import action_check
    x = window.inputs
    direct = model(x.raw_z, action_check.direct_controls(x.controls, x.duration), x.duration, x.grid)
    rolled = evaluation.unit_rollout(model, x.raw_z, x.controls, x.duration, x.grid)
    raw12, target12, grid12 = evaluation.spatial_view(window, 12)
    coarse = model(raw12, action_check.direct_controls(x.controls, x.duration), x.duration, grid12)
    return direct, rolled, coarse, target12, grid12


def test_run_and_compare(vdp_cache, real, env, tmp_path, monkeypatch, capsys):
    tool = _tool("claim_eval")
    from po_jepa.runtime import action_check
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    # the pre-registered probe is pool4 on 100 train trajectories; the 40-trajectory fixture uses kind mean on 6 of them
    monkeypatch.setattr(tool, "PROBE_KIND", "mean"); monkeypatch.setattr(tool, "PROBE_TRAJECTORIES", 6)
    ids = _tool("action_check").train_subset(6)
    probe = _val_probe(vdp_cache, tmp_path/"probe", tuple(ids), "train", rank=True)
    loss0 = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(.5), loss0))
    refused = _job(tmp_path/"refused")
    for name, folder, kind, fit_ids in (("val", "pv", "mean", (0, 6, 12, 18, 24, 30)), ("other", "po", "mean", (0, 6, 12, 18, 24, 30))):
        _val_probe(vdp_cache, tmp_path/folder, fit_ids, "validation" if name == "val" else "train")
        with pytest.raises(SystemExit, match="pre-registered probe|split it declares"):
            tool.main(["run", "--job", str(refused), "--features", str(vdp_cache), "--probe", str(tmp_path/folder),
                       "--device", "cpu", "--limit", "2", "--output", str(tmp_path/f"refused-{name}.json")])
    monkeypatch.setattr(tool, "PROBE_KIND", "pool4")
    with pytest.raises(SystemExit, match="pre-registered probe"):
        tool.main(["run", "--job", str(refused), "--features", str(vdp_cache), "--probe", str(tmp_path/"probe"),
                   "--device", "cpu", "--limit", "2", "--output", str(tmp_path/"refused-kind.json")])
    monkeypatch.setattr(tool, "PROBE_KIND", "mean")
    reports = {}
    for name, gain in (("a", .5), ("b", 0.)):
        model = Curved(gain) if gain else ReadsActions(gain)
        monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
        job = _job(tmp_path/name)
        # stored rows: written from an independent computation of the three distances (all windows)
        keys = [k for k in action_check.window_keys("test")]
        stored = []
        for k in keys:
            w = action_check.load_window(vdp_cache, "test", k, "cpu")
            direct, rolled, coarse, target12, _ = _expected(model, w, loss)
            stored += [(k, 16, dict(future_jepa_distance=_d(direct[0].numpy(), w.target.raw_z[0].numpy()),
                                    rollout_future_jepa_distance=_d(rolled[0].numpy(), w.target.raw_z[0].numpy()))),
                       (k, 12, dict(future_jepa_distance=_d(coarse[0].numpy(), target12[0].numpy())))]
        _stored(job, "po_jepa_full", stored)
        out = tmp_path/f"{name}.json"
        tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--probe", str(tmp_path/"probe"),
                   "--device", "cpu", "--output", str(out)])
        r = reports[name] = json.loads(out.read_text())
        assert r["kind"] == "claim_eval" and len(r["rows"]) == 80 and r["stored_check"]["agrees"]
        assert all(r["stored_check"][k]["compared"] == 80 for k in ("direct", "rollout", "coarse"))
        assert r["probe"]["split"] == "train" and r["scientific_conclusions_verified"] is False
        system = systems.get()
        for row in r["rows"][::7]:
            tid, s, t = row["trajectory_id"], row["start_tick"], int(row["duration_cycles"])
            states, _ = system.frames(tid)
            y = [state_readout.target("van_der_pol", q, {}) for q in states]
            assert row["ball"]["start"] == pytest.approx(list(y[s])) and row["ball"]["end"] == pytest.approx(list(y[s+t]))
            raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
            # identity bins by hand
            e = np.abs(_ln_tokens(raw[s])-_ln_tokens(raw[s+t])).mean(-1)
            masks = tool.bin_masks(tool.token_distance(y[s], y[s+t]))
            for b in tool.BINS:
                assert row["bins"]["identity"][b] == pytest.approx(float(e[masks[b]].sum()), rel=1e-5, abs=1e-9)
                assert row["tokens"][b] == int(masks[b].sum())
            assert sum(row["bins"]["direct"].values()) == pytest.approx(256*row["distance"]["direct"], rel=1e-6)
            w = action_check.load_window(vdp_cache, "test", (tid, s, float(t)), "cpu")
            direct, rolled, coarse, target12, grid12 = _expected(model, w, loss)
            yend = np.asarray(y[s+t])
            assert row["readout"]["direct"] == pytest.approx(np.linalg.norm(probe(direct)[0]-yend), rel=1e-5)  # batch vs single matmul
            assert row["readout"]["rollout"] == pytest.approx(np.linalg.norm(probe(rolled)[0]-yend), rel=1e-5)  # batch vs single matmul
            if name == "a" and t > 1:      # the curved model's rollout is not its direct prediction
                assert abs(row["distance"]["rollout"]-row["distance"]["direct"]) > 1e-4
                assert row["readout"]["rollout"] != pytest.approx(row["readout"]["direct"], rel=1e-3)
            assert row["readout"]["stay"] == pytest.approx(np.linalg.norm(probe(w.inputs.raw_z)[0]-yend), rel=1e-5)  # batch vs single matmul
            assert row["readout"]["floor"] == pytest.approx(np.linalg.norm(probe(w.target.raw_z)[0]-yend), rel=1e-5)  # batch vs single matmul
            up = geometry.build_spatial_transfer(grid12, target_height=16, target_width=16)
            assert row["readout"]["floor_coarse"] == pytest.approx(
                np.linalg.norm(probe(geometry.apply_spatial_transfer(target12, up))[0]-yend), rel=1e-5)
            assert row["readout"]["coarse"] == pytest.approx(
                np.linalg.norm(probe(geometry.apply_spatial_transfer(coarse, up))[0]-yend), rel=1e-5)
            assert row["reference"]["state_stay"] == pytest.approx(np.linalg.norm(np.asarray(y[s])-yend))
            if s >= 1:
                lin = np.asarray(y[s])+t*(np.asarray(y[s])-np.asarray(y[s-1]))
                assert row["reference"]["linear"] == pytest.approx(np.linalg.norm(lin-yend))
            else:
                assert "linear" not in row["reference"]
        # the score from the bins equals the summarize_ladder-style score from window means
        for t, v in r["by_duration"].items():
            assert v["gain"]["direct"] == pytest.approx(v["gain_from_means"]["direct"], rel=1e-9)
            assert v["reference_rms"]["linear_windows"] == 16
    # the action-blind model (gain 0) is the identity plus a constant shift in channel 0
    capsys.readouterr()
    tool.main(["compare", "--runs", f"a={tmp_path/'a.json'}", f"b={tmp_path/'b.json'}", "--method", "b", "--tf", "a",
               "--control", "a", "--output", str(tmp_path/"cmp.json")])
    c = json.loads((tmp_path/"cmp.json").read_text())
    assert c["stored_check_failed"] == [] and set(c["pairs"]) == {"a-b", "b-a"}
    p = c["pairs"]["a-b"]
    assert sum(p["contributions"].values()) == pytest.approx(p["score_difference"])
    assert p["score_difference"] == pytest.approx(reports["a"]["overall"]["score"]["direct"]-reports["b"]["overall"]["score"]["direct"])
    assert "C4" in c["checks"] and set(c["checks"]["C3"]["relative"]) == {"a"}
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["compare", "--runs", f"a={tmp_path/'a.json'}", "--method", "a", "--output", str(tmp_path/"cmp.json")])
    # a run whose stored evaluation differs: refused by compare's checks, and flagged by run
    bad = json.loads((tmp_path/"b.json").read_text()); bad["stored_check"]["agrees"] = False
    (tmp_path/"bad.json").write_text(json.dumps(bad))
    tool.main(["compare", "--runs", f"a={tmp_path/'a.json'}", f"bad={tmp_path/'bad.json'}", "--method", "bad", "--tf", "a",
               "--output", str(tmp_path/"cmp2.json")])
    c2 = json.loads((tmp_path/"cmp2.json").read_text())
    assert c2["stored_check_failed"] == ["bad"] and c2["checks"] is None
    assert c["limit"] is None and c["checks_withheld"] is None and c2["checks_withheld"] == "stored evaluation check failed"
    # Codex CLAIM1 (interim): another probe is refused; a --limit quick look gets numbers but no checks
    other_probe = json.loads((tmp_path/"b.json").read_text()); other_probe["probe"]["weight_sha256"] = "0"*64
    (tmp_path/"op.json").write_text(json.dumps(other_probe))
    with pytest.raises(SystemExit, match="probe"):
        tool.main(["compare", "--runs", f"a={tmp_path/'a.json'}", f"op={tmp_path/'op.json'}", "--method", "a",
                   "--output", str(tmp_path/"cmp4.json")])
    quick = {n: json.loads((tmp_path/f"{n}.json").read_text()) for n in ("a", "b")}
    for n, r in quick.items():
        r["limit"] = 2; (tmp_path/f"q{n}.json").write_text(json.dumps(r))
    tool.main(["compare", "--runs", f"a={tmp_path/'qa.json'}", f"b={tmp_path/'qb.json'}", "--method", "b", "--tf", "a",
               "--output", str(tmp_path/"cmp5.json")])
    c5 = json.loads((tmp_path/"cmp5.json").read_text())
    assert c5["checks"] is None and "--limit" in c5["checks_withheld"] and c5["pairs"]["a-b"] == c["pairs"]["a-b"]
    # other windows are refused
    other = json.loads((tmp_path/"b.json").read_text()); other["rows"] = other["rows"][:-1]
    (tmp_path/"other.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="other windows"):
        tool.main(["compare", "--runs", f"a={tmp_path/'a.json'}", f"o={tmp_path/'other.json'}", "--method", "a",
                   "--output", str(tmp_path/"cmp3.json")])


def test_run_flags_a_stored_mismatch(vdp_cache, real, env, tmp_path, monkeypatch):
    tool = _tool("claim_eval")
    monkeypatch.setattr(os, "environ", dict(os.environ))
    loss = comparison.build_condition("identity", "cpu")[1]
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(.5), loss))
    job = _job(tmp_path)
    _stored(job, "po_jepa_full", [((36, 0, 1.), 16, dict(future_jepa_distance=9., rollout_future_jepa_distance=9.))])
    tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu", "--limit", "2",
               "--output", str(tmp_path/"r.json")])
    r = json.loads((tmp_path/"r.json").read_text())
    assert r["stored_check"]["agrees"] is False and r["stored_check"]["direct"]["compared"] == 1
    assert r["probe"] is None and "readout" not in r["rows"][0] and "readout_rms" not in r["by_duration"]["1"]
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu", "--output", str(tmp_path/"r.json")])


class Curved(ReadsActions):
    """ReadsActions plus .3 T^2 in channel 1: unit rollout (T steps of one cycle) differs from the direct prediction."""
    def forward(self, raw, controls, duration, grid):
        out = super().forward(raw, controls, duration, grid)
        out[..., 1] += .3*float(duration[0])**2
        return out


def _ln_tokens(z):
    z = np.asarray(z, dtype=np.float64)
    return (z-z.mean(-1, keepdims=True))/np.sqrt(z.var(-1, keepdims=True)+1e-5)

"""T1 shrinkage attribution (tools/shrinkage_attribution.py): the motion ratio alpha of trained jobs and the T1 checks.

Cache fixture: the van_der_pol:40 fake-encoder cache of test_act_action_check (test trajectories 36-39, five starts).
"""
import copy
import json
import os
import shutil

import numpy as np
import pytest
import torch

from po_jepa import systems
from po_jepa.runtime import comparison, state_readout, v7jobs
from test_act_action_check import (ReadsActions, _d, _job, _loader, _tool, _val_probe, env, vdp_cache,  # noqa: F401
                                   vdp_truth)
from test_s25c_long_horizon import active, real  # noqa: F401
from test_claim_eval import _ln_tokens, _stored


def _t1(tmp_path=None):
    """The tool, imported from a folder that also holds claim_eval.py (as on the machines)."""
    return _tool("shrinkage_attribution")


def test_motion_sums_by_hand(active):
    tool = _t1()
    loss = comparison.build_condition("identity", "cpu")[1]
    g = torch.Generator().manual_seed(0)
    z0, zt, p = (torch.randn(1, 256, 32, generator=g)*s+m for s, m in ((1., 0.), (2., 1.), (1.5, -.5)))
    masks = dict(near=np.arange(256) < 10, mid=(np.arange(256) >= 10) & (np.arange(256) < 50), far=np.arange(256) >= 50)
    s = tool.motion_sums(z0, p, zt, masks, loss)
    l0, lt, lp = (_ln_tokens(x[0].numpy()) for x in (z0, zt, p))
    dp, dt = lp-l0, lt-l0
    for region, m in (*masks.items(), ("all", slice(None))):
        assert s[region]["ip"] == pytest.approx(float((dp*dt).sum(-1)[m].sum()), rel=1e-6)
        assert s[region]["et"] == pytest.approx(float((dt*dt).sum(-1)[m].sum()), rel=1e-6)
        assert s[region]["ep"] == pytest.approx(float((dp*dp).sum(-1)[m].sum()), rel=1e-6)
    assert s["all"]["ip"] == pytest.approx(sum(s[b]["ip"] for b in ("near", "mid", "far")))
    # identity: no motion; perfect prediction: alpha = 1
    still = tool.motion_sums(z0, z0, zt, masks, loss)
    assert still["all"]["ip"] == 0. and still["all"]["ep"] == 0.
    perfect = tool.motion_sums(z0, zt, zt, masks, loss)
    assert perfect["all"]["ip"] == pytest.approx(perfect["all"]["et"]) == pytest.approx(perfect["all"]["ep"])


def test_alpha_and_shrinkage_in_ln_space(active):
    """A prediction that moves a fraction a of the way has alpha close to a when the change is small against the token
    (LN is homogeneous only to first order, plan §2.1 Lemma 1; real start and target frames are strongly correlated)."""
    tool = _t1()
    loss = comparison.build_condition("identity", "cpu")[1]
    g = torch.Generator().manual_seed(1)
    z0 = torch.randn(1, 256, 64, generator=g)
    zt = z0+.1*torch.randn(1, 256, 64, generator=g)
    ln = lambda z: torch.nn.functional.layer_norm(z, (64,), eps=float(loss.layer_norm_epsilon))
    l0, lt = ln(z0), ln(zt)
    masks = tool._claim_eval().bin_masks(np.full(256, 5.))
    rows = []
    for a in (.25, .7):
        p = l0+a*(lt-l0)
        s = tool.motion_sums(l0, p, lt, masks, loss)
        alpha, ratio = tool.alpha_feature([dict(motion=s)], "all")
        assert alpha == pytest.approx(a, abs=2e-2) and ratio == pytest.approx(a, abs=2e-2)
        rows.append(alpha)
    assert rows[0] < rows[1]
    assert tool.alpha_feature([dict(motion=s)], "near") == (None, None)      # no token in the bin


def test_displacement_class():
    tool = _t1()
    assert tool.displacement_class([0., 0.], [3., 4.]) == (5./16, "still")
    assert tool.displacement_class([0., 0.], [16., 0.])[1] == "small"
    assert tool.displacement_class([0., 0.], [0., 31.9])[1] == "small"
    assert tool.displacement_class([0., 0.], [0., 32.])[1] == "large"


def _rows(trajectories, per_t, readout=None):
    """Fake rows: per_t {T: (ip, et)} the same for every trajectory unless a callable of the trajectory id."""
    rows = []
    for tid in trajectories:
        for t, v in per_t.items():
            ip, et = v(tid) if callable(v) else v
            m = dict(ip=ip, et=et, ep=abs(ip))
            row = dict(trajectory_id=tid, start_tick=0, duration_cycles=float(t), ball=dict(start=[0., 0.], end=[1., 1.]),
                       motion={r: dict(m) for r in ("near", "mid", "far", "all")}, displacement_class="small",
                       displacement_tokens=1.5, jepa_distance=0.)
            if readout is not None:
                row["readout"] = dict(predicted=[readout*2., 0.], probe_floor=[1.8, 0.], true=[2., 0.])
            rows.append(row)
    return rows


def _report(rows, condition, structure, seed=1703, updates=2000, variant=None):
    tool = _t1()
    registered = tool.registered_windows([(r["trajectory_id"], r["start_tick"], r["duration_cycles"]) for r in rows])
    return dict(kind=tool.KIND, dataset="d", cache_identity=dict(x=1), limit=None, seed=seed, rows=rows, probe=None,
                condition=condition, structure=structure, best=None, stored_check=dict(agrees=True), registered=registered,
                updates=updates, variant=dict(variant or {}, **({"structure": structure} if structure != "be" else {})),
                **tool.summarize(rows))


def test_summary_and_bootstrap_by_hand():
    tool = _t1()
    ids = list(range(10))
    a = _report(_rows(ids, {1: (3., 4.), 2: (1., 4.)}), "po_jepa_no_consistency", "lf")
    b = _report(_rows(ids, {1: (2., 4.), 2: (1., 4.)}), "po_jepa_full", "lf")
    # alpha: T=1 .75 and .5, T=2 .25 and .25 -> means .5 and .375
    assert a["overall"]["alpha"]["near"] == pytest.approx(.5) and b["overall"]["alpha"]["near"] == pytest.approx(.375)
    assert a["by_duration"]["1"]["by_class"]["small"]["alpha"]["all"] == pytest.approx(.75)
    assert a["by_duration"]["1"]["by_class"]["large"] == dict(windows=0, alpha=None, alpha_readout=None)
    r = tool.bootstrap_difference(a, b, "near")
    # every trajectory has the same sums: every resample gives the same difference
    assert r["difference"] == pytest.approx(.125) and r["ci95"] == pytest.approx([.125, .125]) and r["excludes_zero"]
    same = tool.bootstrap_difference(a, a, "near")
    assert same["difference"] == 0. and same["ci95"] == [0., 0.] and not same["excludes_zero"]
    # heterogeneous trajectories: the interval brackets the point estimate and is reproducible
    c = _report(_rows(ids, {1: lambda tid: (float(tid % 3), 4.), 2: (1., 4.)}), "po_jepa_full", "lf")
    r1, r2 = tool.bootstrap_difference(a, c, "near"), tool.bootstrap_difference(a, c, "near")
    assert r1 == r2 and r1["ci95"][0] <= r1["difference"] <= r1["ci95"][1] and r1["ci95"][0] < r1["ci95"][1]
    assert tool.attribution_share(.8, .6) == pytest.approx(.5) and tool.attribution_share(.8, 1.) is None
    # paired: two identical heterogeneous arms differ by exactly 0 in every draw
    h = _report(_rows(ids, {1: lambda tid: (float(tid), 4.+tid), 2: lambda tid: (1., 1.+tid % 4)}), "po_jepa_full", "lf")
    assert tool.bootstrap_difference(h, copy.deepcopy(h), "near")["ci95"] == [0., 0.]
    # one draw for every T: x leads at T = 1 by exactly what it trails at T = 2 in every trajectory, so with the same
    # draw for both T the mean difference is 0 in every draw (independent draws per T would give a non-zero width)
    x = _report(_rows(ids, {1: lambda tid: (float(tid), 10.), 2: lambda tid: (0., 10.)}), "po_jepa_full", "lf")
    y = _report(_rows(ids, {1: lambda tid: (0., 10.), 2: lambda tid: (float(tid), 10.)}), "po_jepa_full", "lf")
    r = tool.bootstrap_difference(x, y, "near")
    assert r["difference"] == pytest.approx(0., abs=1e-12) and r["ci95"] == pytest.approx([0., 0.], abs=1e-12)


def test_checks_logic():
    tool = _t1()
    ids = list(range(8))
    def arm(ip, cond, struct, readout=None):
        return _report(_rows(ids, {t: (ip, 4.) for t in (1, 2, 4, 8)}, readout), cond, struct)
    nospace, lf, cur = arm(3.2, "po_jepa_no_consistency", "lf"), arm(2.4, "po_jepa_full", "lf"), arm(2., "po_jepa_full", "be")
    r = tool.checks(dict(lf_nospace=nospace, lf=lf, current=cur))["primary"]
    assert r["ordering_holds"] and r["verdict"] == "direction supported on this dataset and seed"
    assert r["attribution_share_lf"] == pytest.approx((.8-.6)/(1-.6))
    assert r["attribution_reading_lf"].startswith("penalty is the main cause")
    # equality: LF = current passes the second clause, LF-nospace = LF fails the first (strict)
    assert tool.checks(dict(lf_nospace=nospace, lf=lf, current=arm(2.4, "po_jepa_full", "be")))["primary"]["lf_not_below_current"]
    r2 = tool.checks(dict(lf_nospace=arm(2.4, "po_jepa_no_consistency", "lf"), lf=lf, current=cur))["primary"]
    assert not r2["lf_nospace_above_lf"] and r2["verdict"].startswith("not supported")
    r3 = tool.checks(dict(lf_nospace=nospace, lf=lf, current=arm(2.6, "po_jepa_full", "be")))["primary"]
    assert r3["verdict"].startswith("partly supported")
    assert tool.checks(dict(lf=lf, current=cur)) == dict(pending="no 'lf_nospace' run given")
    # Codex T1a P3-1: the first clause is strict ">" with no tolerance; a tiny positive difference passes
    tiny = tool.checks(dict(lf_nospace=arm(2.4+4e-9, "po_jepa_no_consistency", "lf"), lf=lf, current=cur))["primary"]
    assert tiny["lf_nospace_above_lf"]
    # the current-structure contrast and the readout level are reported when given
    full = tool.checks(dict(lf_nospace=arm(3.2, "po_jepa_no_consistency", "lf", .9), lf=arm(2.4, "po_jepa_full", "lf", .7),
                            current=arm(2., "po_jepa_full", "be", .6), current_nocons=arm(2.2, "po_jepa_no_consistency", "be", .8)))
    assert full["current_structure"]["nocons_above"] and full["current_structure"]["attribution_share"] == pytest.approx(.05/.5)
    assert full["current_structure"]["attribution_reading"].startswith("penalty explains a minor part")
    assert full["readout"]["alpha"]["lf_nospace"] == pytest.approx(.9) and full["readout"]["ordering_holds"]
    assert full["readout"]["probe_floor"]["lf"] == pytest.approx(.9)
    assert len(full["pending_clauses"]) == 2


def test_compare_refuses_mismatches(tmp_path):
    tool = _t1()
    ids = list(range(4))
    four = lambda ip: {t: (ip, 4.) for t in (1, 2, 4, 8)}
    good = dict(lf_nospace=_report(_rows(ids, four(3.)), "po_jepa_no_consistency", "lf"),
                lf=_report(_rows(ids, four(2.)), "po_jepa_full", "lf"),
                current=_report(_rows(ids, four(1.)), "po_jepa_full", "be"))
    def write(reports, tag):
        args = []
        for n, r in reports.items():
            p = tmp_path/f"{tag}-{n}.json"; p.write_text(json.dumps(r)); args.append(f"{n}={p}")
        return args
    tool.main(["compare", "--runs", *write(good, "ok"), "--output", str(tmp_path/"ok.json")])
    c = json.loads((tmp_path/"ok.json").read_text())
    assert c["checks"]["primary"]["ordering_holds"] and c["checks_withheld"] is None
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["compare", "--runs", *write(good, "ok"), "--output", str(tmp_path/"ok.json")])
    wrong_role = dict(good, lf=good["current"])
    with pytest.raises(SystemExit, match="role lf needs"):
        tool.main(["compare", "--runs", *write(wrong_role, "role"), "--output", str(tmp_path/"role.json")])
    other_seed = dict(good, lf=dict(good["lf"], seed=1704))
    with pytest.raises(SystemExit, match="seed"):
        tool.main(["compare", "--runs", *write(other_seed, "seed"), "--output", str(tmp_path/"seed.json")])
    fewer = dict(good, lf=dict(good["lf"], rows=good["lf"]["rows"][:-1]))
    with pytest.raises(SystemExit, match="other windows"):
        tool.main(["compare", "--runs", *write(fewer, "few"), "--output", str(tmp_path/"few.json")])
    bad = dict(good, lf=dict(good["lf"], stored_check=dict(agrees=False)))
    tool.main(["compare", "--runs", *write(bad, "bad"), "--output", str(tmp_path/"bad.json")])
    b = json.loads((tmp_path/"bad.json").read_text())
    assert b["checks"] is None and b["stored_check_failed"] == ["lf"]
    # Codex T1a P2-2: arms that share a gap (only T = 1, or a missing window) are not judged
    only1 = {n: _report([w for w in r["rows"] if w["duration_cycles"] == 1.], r["condition"], r["structure"]) for n, r in good.items()}
    tool.main(["compare", "--runs", *write(only1, "t1"), "--output", str(tmp_path/"t1.json")])
    c1 = json.loads((tmp_path/"t1.json").read_text())
    assert c1["checks"] is None and "duration" in c1["checks_withheld"] and set(c1["coverage_problems"]) == set(good)
    gap = {n: dict(r, rows=r["rows"][1:]) for n, r in good.items()}
    tool.main(["compare", "--runs", *write(gap, "gap"), "--output", str(tmp_path/"gap.json")])
    assert json.loads((tmp_path/"gap.json").read_text())["checks"] is None
    # Codex T1a P2-1: another training budget or another variant key is not judged; the table shows both
    for tag, change in (("upd", dict(updates=20)), ("var", dict(variant=dict(consistency_normalization="balanced")))):
        other = dict(good, current=dict(good["current"], **change))
        tool.main(["compare", "--runs", *write(other, tag), "--output", str(tmp_path/f"{tag}.json")])
        o = json.loads((tmp_path/f"{tag}.json").read_text())
        assert o["checks"] is None and o["arm_problem"] and "arms not comparable" in o["checks_withheld"]
    assert c["table"]["lf"]["updates"] == 2000 and c["table"]["lf"]["variant"] == dict(structure="lf")


def test_run_end_to_end(vdp_cache, real, env, tmp_path, monkeypatch):
    tool = _t1()
    ce = tool._claim_eval()
    from po_jepa.runtime import action_check
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(ce, "PROBE_KIND", "mean"); monkeypatch.setattr(ce, "PROBE_TRAJECTORIES", 6)
    monkeypatch.setattr(tool, "_claim_eval", lambda: ce)
    ids = _tool("action_check").train_subset(6)
    probe = _val_probe(vdp_cache, tmp_path/"probe", tuple(ids), "train", rank=True)
    loss = comparison.build_condition("identity", "cpu")[1]
    model = ReadsActions(.5)
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(model, loss))
    job = _job(tmp_path/"a")
    keys = list(action_check.window_keys("test"))
    stored = []
    for k in keys:
        w = action_check.load_window(vdp_cache, "test", k, "cpu")
        x = w.inputs
        p = model(x.raw_z, action_check.direct_controls(x.controls, x.duration), x.duration, x.grid)
        stored.append((k, 16, dict(future_jepa_distance=_d(p[0].numpy(), w.target.raw_z[0].numpy()))))
    _stored(job, "po_jepa_full", stored)
    out = tmp_path/"a.json"
    tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--probe", str(tmp_path/"probe"), "--device", "cpu",
               "--output", str(out)])
    r = json.loads(out.read_text())
    assert r["kind"] == "shrinkage_attribution" and len(r["rows"]) == 80 and r["stored_check"]["agrees"]
    assert r["structure"] == "be" and r["scientific_conclusions_verified"] is False
    assert r["registered"]["windows"] == 80 and tool.coverage_problem(r) is None
    system = systems.get()
    for row in r["rows"][::9]:
        tid, s, t = row["trajectory_id"], row["start_tick"], int(row["duration_cycles"])
        states, _ = system.frames(tid)
        y = [state_readout.target("van_der_pol", q, {}) for q in states]
        raw = np.load(vdp_cache/f"{tid:04d}"/"raw_z.npy").astype(np.float32)
        w = action_check.load_window(vdp_cache, "test", (tid, s, float(t)), "cpu")
        x = w.inputs
        p = model(x.raw_z, action_check.direct_controls(x.controls, x.duration), x.duration, x.grid)[0].double().numpy()
        l0, lt, lp = _ln_tokens(raw[s]), _ln_tokens(raw[s+t]), _ln_tokens(p)
        masks = ce.bin_masks(ce.token_distance(y[s], y[s+t]))
        for b in ("near", "mid", "far"):
            assert row["motion"][b]["ip"] == pytest.approx(float(((lp-l0)*(lt-l0)).sum(-1)[masks[b]].sum()), rel=1e-7, abs=1e-9)
            assert row["motion"][b]["et"] == pytest.approx(float(((lt-l0)**2).sum(-1)[masks[b]].sum()), rel=1e-7, abs=1e-9)
        true = np.asarray(y[s+t])-np.asarray(y[s])
        assert row["readout"]["true"] == pytest.approx(list(true))
        both = probe(torch.stack([torch.from_numpy(p).float(), torch.from_numpy(raw[s])]))
        assert row["readout"]["predicted"] == pytest.approx(list(both[0]-both[1]), rel=1e-7, abs=1e-9)
        assert row["displacement_tokens"] == pytest.approx(np.linalg.norm(true)/16.)
    # the identity arm (prediction = start frame) has alpha 0 everywhere; a stored mismatch is flagged
    monkeypatch.setattr(v7jobs, "load_for_evaluation", _loader(ReadsActions(0.), loss))
    job0 = _job(tmp_path/"b")
    _stored(job0, "po_jepa_full", [((36, 0, 1.), 16, dict(future_jepa_distance=9.))])
    tool.main(["run", "--job", str(job0), "--features", str(vdp_cache), "--device", "cpu", "--limit", "2",
               "--output", str(tmp_path/"b.json")])
    r0 = json.loads((tmp_path/"b.json").read_text())
    assert r0["stored_check"]["agrees"] is False and r0["probe"] is None and "readout" not in r0["rows"][0]
    with pytest.raises(SystemExit, match="exists"):
        tool.main(["run", "--job", str(job0), "--features", str(vdp_cache), "--device", "cpu", "--output", str(tmp_path/"b.json")])


def test_bootstrap_uses_each_arms_own_denominator_and_readings():
    tool = _t1()
    ids = list(range(6))
    a = _report(_rows(ids, {1: (2., 4.)}), "po_jepa_no_consistency", "lf")          # alpha .5
    b = _report(_rows(ids, {1: (2., 8.)}), "po_jepa_full", "lf")                    # alpha .25
    r = tool.bootstrap_difference(a, b, "near")
    assert r["difference"] == pytest.approx(.25) and r["ci95"] == pytest.approx([.25, .25])
    assert tool._reading(.3).startswith("penalty explains a sizeable part")
    assert tool._reading(.5).startswith("penalty is the main cause") and tool._reading(.19).startswith("penalty explains a minor")
    assert tool._reading(None).startswith("undefined")


def test_stored_check_needs_every_window():
    tool = _t1()
    rows = [dict(trajectory_id=1, start_tick=0, duration_cycles=1., jepa_distance=.5),
            dict(trajectory_id=1, start_tick=0, duration_cycles=2., jepa_distance=.6)]
    full = {(1, 0, 1., 16): dict(future_jepa_distance=.5), (1, 0, 2., 16): dict(future_jepa_distance=.6+5e-6)}
    assert tool.stored_check(rows, full)["agrees"]
    part = {(1, 0, 1., 16): dict(future_jepa_distance=.5)}
    c = tool.stored_check(rows, part)
    assert c["compared"] == 1 and c["agrees"] is False
    assert tool.stored_check(rows, {**full, (1, 0, 2., 16): dict(future_jepa_distance=.61)})["agrees"] is False
    grid12 = {(1, 0, 1., 12): dict(future_jepa_distance=.5), (1, 0, 2., 12): dict(future_jepa_distance=.6)}
    assert tool.stored_check(rows, grid12)["compared"] == 0


def test_run_cross_version_reads_with_v7load(vdp_cache, real, env, tmp_path, monkeypatch):
    """T1-fix2: --cross-version reads the job with addon.v7load (jobs from machines with another Python patch
    version); without it the registered loader is used. The stored check applies either way."""
    tool = _t1()
    ce = tool._claim_eval()
    from po_jepa.runtime import action_check
    from po_jepa.runtime.addon import v7load
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(tool, "_claim_eval", lambda: ce)
    loss = comparison.build_condition("identity", "cpu")[1]
    model = ReadsActions(.5)
    seen = []
    monkeypatch.setattr(comparison, "build_condition", lambda condition, device: (model, loss))
    def cross(job_dir, condition, m, *, loss_config, features, device):
        assert m is model and loss_config is loss and condition == "po_jepa_full"
        seen.append((str(job_dir), str(features)))
        return dict(best=dict(step=9, checkpoint_sha256="cd"*32), source_files_sha256={})
    monkeypatch.setattr(v7load, "load_v7_selected", cross)
    def registered(condition, training_run, device):
        raise AssertionError("the registered loader must not be used with --cross-version")
    monkeypatch.setattr(v7jobs, "load_for_evaluation", registered)
    job = _job(tmp_path/"x")
    keys = [k for k in _tool("action_check").limited_keys("test", 2) if float(k[2]) in tool.DURATIONS]
    stored = []
    for k in keys:
        w = action_check.load_window(vdp_cache, "test", k, "cpu")
        x = w.inputs
        p = model(x.raw_z, action_check.direct_controls(x.controls, x.duration), x.duration, x.grid)
        stored.append((k, 16, dict(future_jepa_distance=_d(p[0].numpy(), w.target.raw_z[0].numpy()))))
    _stored(job, "po_jepa_full", stored)
    out = tmp_path/"x.json"
    tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu", "--limit", "2",
               "--cross-version", "--output", str(out)])
    r = json.loads(out.read_text())
    assert len(seen) == 1 and seen[0][1] == str(vdp_cache)
    assert r["loaded_cross_version"] is True and r["registration_sha256"] is None and "cross_version" in r
    assert r["best"] == dict(step=9, checkpoint_sha256="cd"*32) and r["stored_check"]["agrees"]
    # a stored mismatch on the cross path is flagged as on the registered path (Codex T1-fix2 P3-2)
    bad = _job(tmp_path/"z")
    _stored(bad, "po_jepa_full", [(k, g, dict(future_jepa_distance=v["future_jepa_distance"]+1e-3)) for k, g, v in stored])
    tool.main(["run", "--job", str(bad), "--features", str(vdp_cache), "--device", "cpu", "--limit", "2",
               "--cross-version", "--output", str(tmp_path/"z.json")])
    rz = json.loads((tmp_path/"z.json").read_text())
    assert rz["loaded_cross_version"] is True and rz["stored_check"]["agrees"] is False
    assert rz["stored_check"]["max_abs_difference"] == pytest.approx(1e-3, rel=1e-3)
    seen.pop()
    # without the flag the registered loader is used (and here refuses)
    with pytest.raises(AssertionError, match="registered loader"):
        tool.main(["run", "--job", str(job), "--features", str(vdp_cache), "--device", "cpu", "--limit", "2",
                   "--output", str(tmp_path/"y.json")])
    assert len(seen) == 1

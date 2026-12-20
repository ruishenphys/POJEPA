"""E2 double-well barrier-crossing columns (open item from E3: certify.coverage needs crossing_trajectories)."""
from types import SimpleNamespace

import numpy as np

from po_jepa.physics_exam_v2.e2 import pipeline as P
from po_jepa.physics_exam_v2.e2 import slots as SL
from po_jepa.physics_exam_v2.e2 import windows as W

from test_e2_chain import table


def dw(x):
    """A double-well trajectory with x_well = 1 (a1 = a3 = 1); y = 0."""
    x = np.asarray(x, np.float64)
    return SimpleNamespace(trajectory_id=3, states=np.stack((x, np.zeros_like(x)), 1), coefficients={"a1": 2., "a3": 2.})


def test_window_crossing_uses_the_history_label_and_both_branches():
    # history in the right well, window start in the central band, back to the right well: no crossing
    T = dw([.9, .8, .1, .2, .7, .9])
    assert W.dw_well(T) == 1.
    assert W.dw_window_crossing(T, 2, 3) == {"own_crosses": False, "intervention_crosses": False, "any_crosses": False,
                                             "final_well_changed": False}
    # same window, own branch reaches the left well: crossing
    T = dw([.9, .8, .1, -.2, -.7, -.9])
    assert W.dw_window_crossing(T, 2, 3)["own_crosses"] is True
    # own branch stays, the u' branch crosses: crossing_any only
    T = dw([.9, .8, .1, .2, .7, .9])
    cf = np.stack((np.array([.1, -.3, -.8, -.9]), np.zeros(4)), 1)
    f = W.dw_window_crossing(T, 2, 3, cf)
    assert f["own_crosses"] is False and f["intervention_crosses"] is True and f["any_crosses"] is True


def test_window_crossing_rejects_a_bad_well_or_short_branch():
    import pytest
    T = dw([.9, .8, .1, .2])
    T.coefficients = {"a1": -1., "a3": 1.}
    with pytest.raises(ValueError, match="positive"):
        W.dw_well(T)
    T = dw([.9, .8, .1, .2])
    with pytest.raises(ValueError, match="ticks s..s\\+H"):
        W.dw_window_crossing(T, 2, 3)


def test_real_double_well_table_carries_the_columns():
    t = W.build("double_well", range(3), None, horizons=(16,))
    assert t.crossing.dtype == bool and t.crossing_any.dtype == bool and len(t) > 0
    assert np.array_equal(t.crossing, t.crossing_any)                          # no banks: no u' branch
    assert t.select(t.crossing).crossing.all()
    assert t.sha256() != W.WindowTable(**{**{a: getattr(t, a) for a in W.ARRAYS}, "crossing": ~t.crossing}).sha256()


def test_coverage_counts_crossing_trajectories_only_for_the_double_well(monkeypatch):
    t = table(6, code=["double_well"]*6, trajectory_id=[1, 1, 2, 3, 4, 5], horizon=[8]*6,
              keep_qa1=[1, 1, 1, 1, 0, 1], keep_qa2=[1, 1, 1, 1, 1, 0],
              crossing=[1, 1, 0, 0, 1, 1], crossing_any=[1, 1, 1, 0, 1, 1])
    t.keep_qa1, t.keep_qa2 = t.keep_qa1.astype(bool), t.keep_qa2.astype(bool)
    t.crossing, t.crossing_any = t.crossing.astype(bool), t.crossing_any.astype(bool)
    monkeypatch.setattr(P, "load_table", lambda e2, system, split, budget=None: t)
    monkeypatch.setattr(P, "pooled_codes", lambda system: ("double_well",))
    monkeypatch.setattr(P, "slot_specs", lambda system: (("QA1", 8), ("QA2", 8)))
    monkeypatch.setattr(SL, "unit_name", lambda s: s)
    out = SL.coverage_counts("e2", "double_well")
    # QA1: scored rows 0,1,2,3,5 -> own crossing rows 0,1,5 -> trajectories {1, 5}; QA2: scored 0..4 -> any 0,1,2,4 -> {1, 2, 4}
    by = {k.split("/")[1]: v for k, v in out.items()}
    assert by["QA1"]["crossing_trajectories"] == 2 and by["QA2"]["crossing_trajectories"] == 3
    monkeypatch.setattr(P, "pooled_codes", lambda system: ("R1",))
    t.code[:] = "R1"
    assert all("crossing_trajectories" not in v for v in SL.coverage_counts("e2", "R").values())


def test_real_table_with_a_donor_records_all_four_flags(monkeypatch):
    """Addendum R3.9: own, counterfactual and either-branch crossings and the intervention's change of final well are
    recorded per DW window; the u' branch is the re-simulated branch that also gives y_cf_*."""
    from po_jepa.physics_exam_v2.e2 import bank as bank_mod
    from po_jepa.physics_exam_v2.e2.scenes import generator
    rng = np.random.default_rng(0)
    fake = SimpleNamespace(u=rng.uniform(-1, 1, (1, 64, 2)), sha256="fake")
    monkeypatch.setattr(bank_mod, "eligible", lambda u, s: True)
    monkeypatch.setattr(bank_mod, "assign", lambda b, gen, tid, u, s, H: 0)
    t = W.build("double_well", range(4), {"double_well": fake}, horizons=(16,))
    G = generator("double_well")
    for i in range(len(t)):
        T, s, H = G.traj(int(t.trajectory_id[i])), int(t.start[i]), int(t.horizon[i])
        st = G.advance(T.trajectory_id, s, fake.u[0, s:s+H])
        f = W.dw_window_crossing(T, s, H, st)
        assert (t.crossing[i], t.crossing_cf[i], t.crossing_any[i], t.well_changed[i]) == (
            f["own_crosses"], f["intervention_crosses"], f["any_crosses"], f["final_well_changed"])
    assert (t.crossing_any == (t.crossing | t.crossing_cf)).all()
    assert t.crossing_cf.any() or t.well_changed.any() or not t.crossing_any.any()

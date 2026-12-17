"""Dataset revision v1.3 (r10 §5 F1): M1 discs get a real contact model.

Above V_CONTACT (0.05 px/tick) approach speed: elastic impulse (e = 1). Below it: persistent unilateral contact g >= 0, lambda >= 0,
g lambda = 0, released when lambda would turn negative. The six F1 regression tests of r10 §5 (plus the substep convergence the
same row asks for):
  1. two-body fast impact: momentum, restitution e
  2. spring keeps two discs pressed: no interpenetration, no divergence; slow entry; release
  3. three bodies in simultaneous contact: result independent of the processing order (body labels)
  4. no external force, no damping: energy error bounded
  5. damping and inelastic contact: spring PE, KE, damping work, collision loss and action work close the budget (P1-07)
  6. contact-window share <= 20 % overall and <= 30 % per topology and parameter bin under the v1.3 schedule
  7. 32/64/128/256 substeps converge
"""
from dataclasses import replace
import math

import numpy as np
import pytest

from po_jepa.physlaw import contact_audit, core, mechanics
from po_jepa.physlaw.mechanics import OscillatorNet

M = core.model("oscillator_net")
R = M.RADIUS


def make(x0, v0, edges, lengths, masses, k, gamma, trajectory_id=0):
    """A hand-built M1 setup (any n, any springs)."""
    x0 = np.asarray(x0, dtype=np.float64); n = len(x0)
    geo = {"topology": "custom", "rest": x0.copy(), "edges": tuple(edges), "lengths": np.asarray(lengths, dtype=np.float64),
           "x0": x0, "v0": np.asarray(v0, dtype=np.float64)}
    params = {**{f"m{i}": float(masses[i]) for i in range(n)}, "k": float(k), "gamma": float(gamma)}
    return core.Setup("oscillator_net", trajectory_id, params, {}, geo, {"colors": [(200, 40, 40)]*n})


def gaps(states, n):
    x = np.asarray(states)[:, :2*n].reshape(len(states), n, 2)
    return np.array([[math.hypot(*(s[j]-s[i]))-2*R for i in range(n) for j in range(i+1, n)] for s in x])


def residual(tr):
    """Budget residual E(t) - E(0) - W(t) + D(t), relative to the declared energy scale."""
    return np.abs(tr["energy"]-tr["energy"][0]-tr["work"]+tr["dissipation"]).max()/tr["E_scale"]


def touching_state(x, v, n):
    return M.pack(np.asarray(x, dtype=np.float64), np.asarray(v, dtype=np.float64), 0., 0.)


class Inelastic(OscillatorNet):
    """Test-only restitution below 1 (production M1 uses e = 1; r10 §5 F1 adds no coefficient)."""
    RESTITUTION = .6


# ———————————————————— 1. two-body fast impact ————————————————————
def test_two_body_impulse_matches_elastic_formula():
    """Oblique impact of unequal masses at the contact state: v_i' = v_i - (1 + e) m_j / (m_i + m_j) ((v_i - v_j) . n) n,
    tangential parts unchanged, momentum and kinetic energy unchanged."""
    m0, m1 = .7, 1.9
    s = make([[100., 100.], [100.+18*math.cos(.4), 100.+18*math.sin(.4)]], [[1.3, .2], [-.4, .9]], [(0, 1)], [40.], [m0, m1],
             .1, 0.)
    y = touching_state(s.geometry["x0"], s.geometry["v0"], 2)
    out, hits, loss = M._impulses(y, [("collision", (0, 1))], 2, s, False)
    x, v, _, _ = M.unpack(y, 2); _, v2, _, D = M.unpack(out, 2)
    nrm = (x[1]-x[0])/np.hypot(*(x[1]-x[0]))
    vn = float((v[0]-v[1])@nrm)
    assert vn >= mechanics.V_CONTACT and hits[0][2] == "collision"
    np.testing.assert_allclose(v2[0], v[0]-2*m1/(m0+m1)*vn*nrm, rtol=0, atol=1e-13)
    np.testing.assert_allclose(v2[1], v[1]+2*m0/(m0+m1)*vn*nrm, rtol=0, atol=1e-13)
    np.testing.assert_allclose(m0*v2[0]+m1*v2[1], m0*v[0]+m1*v[1], rtol=0, atol=1e-13)
    assert float((v2[0]-v2[1])@nrm) == pytest.approx(-vn, abs=1e-13)                 # e = 1
    assert abs(loss) < 1e-13 and D == pytest.approx(loss, abs=0.)


@pytest.mark.parametrize("v", [1., 3.])
def test_two_body_fast_impact_integrated(v):
    """Head-on at 2 v px/tick relative speed, spring switched off (k = 0, no wall reached): exactly one elastic collision,
    momentum exact, energy conserved, no tick state inside contact, relative velocity reversed (e = 1)."""
    s = make([[90., 128.], [150., 128.]], [[v, 0.], [-v, 0.]], [(0, 1)], [60.], [1., 2.], 0., 0.)
    tr = M.truth(s, np.zeros((32, 2)))
    coll = [e for e in tr["events"] if e[1] == "collision"]
    first_wall = min([e[0] for e in tr["events"] if e[1] == "wall"], default=np.inf)
    assert coll[0][3] is False and coll[0][0] < first_wall
    f = int(np.ceil(coll[0][0]))+2                                  # first frame after the collision (frame f = tick f - 1)
    assert f-1 < first_wall
    assert gaps(tr["states"], 2).min() >= -mechanics.PEN_TOL
    assert np.abs(tr["momentum"][:f+1]-tr["momentum"][0]).max() < 1e-12           # up to the first frame after the hit
    assert residual(tr) < 1e-10 and tr["contact_losses"] == []
    w0 = tr["states"][0][4:6]-tr["states"][0][6:8]
    w1 = tr["states"][f][4:6]-tr["states"][f][6:8]
    assert w0[0] > 0 > w1[0] and abs(w1[0]+w0[0]) < 1e-12 and abs(w1[1]) < 1e-12


# ———————————————————— 2. persistent pressing ————————————————————
def test_spring_holds_pair_in_contact_no_interpenetration():
    """A spring with rest length 5 px pulls two touching discs together while they roll around each other (tangential relative
    speed 1 px/tick): the pair stays in contact for 64 ticks (|g| <= 1e-9 at every tick), carries a contact force every tick,
    never interpenetrates, and the energy (gamma = 0) is conserved with a negligible projection correction."""
    s = make([[119., 128.], [137., 128.]], [[0., -.5], [0., .5]], [(0, 1)], [5.], [1., .7], mechanics.K_A, 0.)
    tr = M.truth(s, np.zeros((64, 2)))
    g = gaps(tr["states"], 2)
    assert np.abs(g).max() <= 1e-9
    x = tr["states"][:, :4].reshape(-1, 2, 2); v = tr["states"][:, 4:8].reshape(-1, 2, 2)
    nrm = (x[:, 1]-x[:, 0])/np.hypot(*(x[:, 1]-x[:, 0]).T)[:, None]
    assert np.abs(((v[:, 1]-v[:, 0])*nrm).sum(-1)).max() <= 1e-12          # velocity-level constraint dg/dt = 0 holds too
    assert sorted(tr["contact_ticks"]) == list(range(-1, 64))
    assert tr["projection"]["count"] > 0 and tr["projection"]["max_dx"] < 1e-10 and abs(tr["projection"]["energy"]) < 1e-10
    assert np.isfinite(tr["states"]).all() and residual(tr) < 1e-10
    assert tr["events"] == []                                     # no impulse: the contact is held by the constraint force


def test_pressing_long_drive_does_not_diverge():
    """128 ticks of a strong action pushing body 0 into a pulled-together cluster (walls included): finite, no interpenetration,
    no unbounded growth: E(t) <= E(0) + W(t) + small."""
    h = 18*math.sqrt(3)/2
    s = make([[119., 128.], [137., 128.], [128., 128.+h]], np.zeros((3, 2)), [(0, 1), (1, 2), (0, 2)], [10., 10., 10.],
             [1., .7, 1.4], mechanics.K_A, .05)
    u = np.zeros((128, 2)); u[10:60] = [.5, .3]; u[70:100] = [-.4, -.5]
    tr = M.truth(s, u)
    assert np.isfinite(tr["states"]).all()
    assert gaps(tr["states"], 3).min() >= -mechanics.PEN_TOL
    assert residual(tr) < 1e-8
    assert (tr["energy"] <= tr["energy"][0]+tr["work"]+1e-8*tr["E_scale"]).all()
    assert len(tr["contact_ticks"]) > 100


def test_slow_approach_enters_contact_then_releases():
    """Approach at about 0.02 px/tick (< V_CONTACT): plastic entry (loss 1/2 mu v_n^2 booked into D), then persistent contact while
    the action presses; the pull at tick 20 makes lambda negative: the pair separates (gap > 0.5 px)."""
    m0, m1 = 1., .8
    s = make([[119., 128.], [137.01, 128.]], [[.01, 0.], [-.01, 0.]], [(0, 1)], [17.], [m0, m1], .02, 0.)
    u = np.zeros((64, 2)); u[:20] = [.3, 0.]; u[20:30] = [-.5, 0.]
    tr = M.truth(s, u)
    entry = [e for e in tr["events"] if e[1] == "contact_start"]
    assert len(entry) == 1 and entry[0][3] is True
    mu = m0*m1/(m0+m1)
    v_in = tr["contact_losses"][0][3][0]
    assert v_in < mechanics.V_CONTACT and tr["contact_losses"][0][2] == pytest.approx(.5*mu*v_in**2, rel=1e-9)
    g = gaps(tr["states"], 2)[:, 0]
    assert g.min() >= -mechanics.PEN_TOL
    assert np.abs(g[3:21]).max() <= 1e-9                           # held in contact while pressed (frames are ticks -1..)
    assert g[31] > .5                                              # released by the pull
    assert residual(tr) < 1e-10


# ———————————————————— 3. three-body simultaneous contact ————————————————————
def _relabel(x, v, edges, lengths, masses, perm):
    """New body b = old body perm[b]."""
    inv = {old: new for new, old in enumerate(perm)}
    e2 = [tuple(sorted((inv[i], inv[j]))) for i, j in edges]
    return np.asarray(x)[list(perm)], np.asarray(v)[list(perm)], e2, list(lengths), [masses[p] for p in perm]


@pytest.mark.parametrize("perm", [(0, 2, 1), (0, 1, 2)])
def test_three_body_cluster_order_independent(perm):
    """Three mutually touching discs at rest pulled together by springs (rest 10 px), body 0 driven: the three contacts are
    solved jointly every step; relabelling bodies 1 and 2 (which reorders the pair list of the contact LCP) gives the same motion
    to 1e-9 px (measured 2e-13). (A rattling cluster with relative speeds is chaotic: round-off differences of a relabelling grow
    there like any other perturbation, so the order test uses the pressed cluster.)"""
    h = 18*math.sqrt(3)/2
    x = [[119., 128.], [137., 128.], [128., 128.+h]]; v = np.zeros((3, 2))
    edges, lengths, masses = [(0, 1), (1, 2), (0, 2)], [10., 10., 10.], [1., .7, 1.4]
    u = np.zeros((32, 2)); u[4:20] = [.3, .2]
    base = M.truth(make(x, v, edges, lengths, masses, mechanics.K_A, 0.), u)
    x2, v2, e2, l2, m2 = _relabel(x, v, edges, lengths, masses, perm)
    other = M.truth(make(x2, v2, e2, l2, m2, mechanics.K_A, 0.), u)
    pa = base["states"][:, :6].reshape(-1, 3, 2); pb = other["states"][:, :6].reshape(-1, 3, 2)[:, np.argsort(perm)]
    assert np.abs(pa-pb).max() < 1e-9
    assert len(base["contact_ticks"]) == 33 and base["events"] == [] and base["projection"]["count"] > 0


def test_simultaneous_impacts_solved_jointly():
    """Discs 1 and 2 hit disc 0 at the same instant from 120 degrees apart. The joint impulse (LCP) is invariant under the order of
    the pair list and conserves momentum and kinetic energy (e = 1); applying the two impulses one after the other would not
    give the same velocities."""
    c = np.array([128., 128.]); d = 18.
    x = np.array([c, c+d*np.array([1., 0.]), c+d*np.array([math.cos(2.1), math.sin(2.1)])])
    v = np.array([[0., 0.], -1.5*(x[1]-c)/d, -1.5*(x[2]-c)/d])
    masses = [1.2, .8, .6]
    s = make(x, v, [(1, 2)], [50.], masses, 1e-3, 0.)
    y = touching_state(x, v, 3)
    a, _, la = M._impulses(y, [("collision", (0, 1)), ("collision", (0, 2))], 3, s, False)
    b, _, lb = M._impulses(y, [("collision", (0, 2)), ("collision", (0, 1))], 3, s, False)
    assert np.array_equal(a, b)
    va = M.unpack(a, 3)[1]
    mm = np.array(masses)
    np.testing.assert_allclose((mm[:, None]*va).sum(0), (mm[:, None]*v).sum(0), atol=1e-13)
    assert abs(la) < 1e-12
    m = np.array(masses)

    def one(vel, i, j):                                               # the two-body elastic map of one pair alone
        nrm = (x[j]-x[i])/np.hypot(*(x[j]-x[i])); vn = float((vel[i]-vel[j])@nrm)
        if vn <= 0.:
            return vel
        vel = vel.copy(); J = 2*m[i]*m[j]/(m[i]+m[j])*vn
        vel[i] -= J/m[i]*nrm; vel[j] += J/m[j]*nrm
        return vel
    a_then_b = one(one(v, 0, 1), 0, 2); b_then_a = one(one(v, 0, 2), 0, 1)
    assert not np.allclose(a_then_b, b_then_a)                        # sequential maps depend on the order ...
    assert not np.allclose(a_then_b, va)                              # ... and the joint map is neither of them
    # relabelled: same physical outcome
    perm = (2, 0, 1)
    x2, v2, _, _, m2 = _relabel(x, v, [], [], masses, perm)
    s2 = make(x2, v2, [], [], m2, 0., 0.)
    inv = {old: new for new, old in enumerate(perm)}
    out2, _, _ = M._impulses(touching_state(x2, v2, 3), [("collision", tuple(sorted((inv[0], inv[1]))))], 3, s2, False)
    np.testing.assert_allclose(M.unpack(out2, 3)[1][np.argsort(perm)], va, atol=1e-13)


# ———————————————————— 4. no force, no damping ————————————————————
@pytest.mark.parametrize("shape,tid", [("pentagon", 2), ("pentagon", 6), ("quad", 3), (None, 0)])
def test_free_undamped_energy_controlled(shape, tid):
    """u = 0, gamma = 0, collisions on: E(t) - E(0) + D(t) (D = the plastic-entry losses only) stays within 1e-8 E_scale (the
    RK4 error of the springs: 2.5e-9 on pentagon id 2 with contact switched off, 2.1e-9 with it on); no interpenetration;
    momentum and angular momentum about the origin are conserved while no wall is hit."""
    base = M.setup(tid, "train", shape)
    s = replace(base, params={**base.params, "gamma": 0.})
    tr = M.truth(s, np.zeros((64, 2)))
    n = M.n_of(s)
    assert residual(tr) < 1e-8
    assert gaps(tr["states"], n).min() >= -mechanics.PEN_TOL
    if not any(e[1] == "wall" for e in tr["events"]):
        assert np.abs(tr["momentum"]-tr["momentum"][0]).max() < 1e-10
        assert np.abs(tr["angular_momentum"]-tr["angular_momentum"][0]).max() < 1e-7


def test_free_undamped_sample_has_collisions():
    """The undamped pentagon sample above really exercises the impulse path (non-adjacent discs of the floppy five-ring)."""
    base = M.setup(2, "train", "pentagon")
    tr = M.truth(replace(base, params={**base.params, "gamma": 0.}), np.zeros((64, 2)))
    assert sum(e[1] == "collision" for e in tr["events"]) >= 1


# ———————————————————— 5. damping + inelastic contact: energy budget by term ————————————————————
BUDGET_CASES = {
    # e = 1: slow approach (plastic entry), pressed by the action, pulled apart, elastic re-impacts; damping on
    "e=1": (M, [[119., 128.], [137.01, 128.]], [[.01, 0.], [-.01, 0.]], [17.], .02, .05,
            ((0, 12, (.3, .1)), (12, 18, (-.5, 0.)))),
    # e = 0.6: a spring (rest 12 px) pulls the pair into repeated inelastic impacts until it settles into contact
    "e=0.6": (Inelastic(), [[110., 128.], [140., 128.]], [[.6, .2], [-.4, 0.]], [12.], .05, .08,
              ((0, 12, (.4, .1)), (30, 40, (-.2, .3)))),
}


@pytest.mark.parametrize("case", sorted(BUDGET_CASES))
def test_budget_closes_term_by_term(case):
    """KE + spring PE change = action work - damping work - collision loss (+ residual <= 1e-9 E_scale), each term computed
    on its own: W from F0 u_t . (x0(t+1) - x0(t)) (the force is constant in a tick, so this is exact), the collision loss from
    the logged impulses and, independently, from 1/2 mu (1 - e^2) v_n^2 of every two-body hit, the damping work as D minus the
    collision loss (non-negative and non-decreasing)."""
    model, x0, v0, rest, k, gamma, pushes = BUDGET_CASES[case]
    m0, m1 = 1., .8
    s = make(x0, v0, [(0, 1)], rest, [m0, m1], k, gamma)
    u = np.zeros((64, 2))
    for a, b, val in pushes:
        u[a:b] = val
    tr = model.truth(s, u)
    st = tr["states"]
    W_ind = np.concatenate(([0., 0.], np.cumsum([model.F0*u[t]@(st[t+2, :2]-st[t+1, :2]) for t in range(64)])))
    np.testing.assert_allclose(tr["work"], W_ind, rtol=0, atol=1e-9*tr["E_scale"])
    loss_log = np.array([entry[2] for entry in tr["contact_losses"]])
    mu = m0*m1/(m0+m1)
    e_of = lambda v: model.RESTITUTION if v >= mechanics.V_CONTACT else 0.
    loss_ind = np.array([.5*mu*(1-e_of(sp[0])**2)*sp[0]**2 for _, pairs, _, sp in tr["contact_losses"]])
    assert len(loss_log) >= 1 and all(len(pairs) == 1 for _, pairs, _, _ in tr["contact_losses"])
    np.testing.assert_allclose(loss_log, loss_ind, rtol=1e-9, atol=1e-13)
    L = np.zeros(len(st))
    for t_ev, _, l, _ in tr["contact_losses"]:
        L[tr["ticks"] >= t_ev] += l
    damping = tr["dissipation"]-L
    assert damping.min() >= -1e-12 and (np.diff(damping) >= -1e-12).all()
    budget = (tr["kinetic"]-tr["kinetic"][0])+(model.potential(st, s)-model.potential(st[:1], s))-tr["work"]+damping+L
    assert np.abs(budget).max() < 1e-9*tr["E_scale"]
    impacts = [e for e in tr["events"] if e[1] in ("collision", "contact_start")]
    if model.RESTITUTION != 1.:                                     # every impact loses energy and is logged
        assert L[-1] > 0. and any(e[1] == "collision" for e in impacts) and len(tr["contact_losses"]) == len(impacts)
    else:                                                           # e = 1: only the plastic entries are losses
        assert len(tr["contact_losses"]) == sum(e[1] == "contact_start" for e in impacts)


# ———————————————————— 6. contact-window share under the v1.3 schedule ————————————————————
TRAIN_IDS = range(0, 40)


def test_contact_window_share_training_topologies():
    """Training mix (dumbbell + triangle, prand=train, v1.3 schedule, ids 0..39): windows with contact <= 20 % overall and
    <= 30 % in each topology and each parameter bin (contact_audit.gate). The full-sample numbers are in the F1 audit report."""
    recs = [contact_audit.audit(i) for i in TRAIN_IDS]
    sh = contact_audit.shares(recs)
    assert sh["errors"] == 0 and sh["trajectories"] == len(TRAIN_IDS)
    assert set(sh["topology"]) == {"dumbbell", "triangle"}
    assert contact_audit.gate(sh) == [], contact_audit.gate(sh)


@pytest.mark.xfail(strict=True, reason="r10 F1 gate fails for the held-out five-ring: undamped (gamma = 0) floppy pentagons "
                                       "collide in most windows (audit: pentagon 46 %, gamma=0 bin 100 %); decision pending")
def test_contact_window_share_heldout_pentagon():
    recs = [contact_audit.audit(i, "train", "pentagon") for i in range(12)]
    assert contact_audit.gate(contact_audit.shares(recs)) == []


def test_contact_labels_feed_applicability():
    """Windows with contact lose L2, L5 and L8; contact-free windows keep them (the 'pure spring' / 'with contact' split).
    Pentagon id 6 is a class C (u = 0) trajectory whose non-adjacent discs collide."""
    s, sch, tr = contact_audit.simulate(6, "train", "pentagon")
    assert sch.cls == "C"
    flags = M.contact_ticks(tr)
    assert flags.any() and not flags.all()
    walls = [e[0] for e in tr["events"] if e[1] == "wall"]
    clean = lambda a, b: not any(a <= t < b for t in walls)
    with_c = [t for t in range(0, 60) if flags[t:t+4].any() and clean(t, t+4)]
    without = [t for t in range(0, 60) if not M.window_has_contact(tr, t, t+4) and clean(t, t+4)]
    assert with_c and without
    for t in with_c:
        app = M.applicability(tr, t, 4)
        assert not app["L8"] and not app["L5"] and app["L1"] and app["L4"]      # internal central forces keep L1/L4
    for t in without:
        assert M.applicability(tr, t, 4)["L8"]


def test_near_miss_within_half_pixel_is_a_contact_tick():
    """r10 F1 counts a gap <= 0.5 px as contact even without touching: a pass at 0.3 px flags its ticks, one at 0.8 px does not."""
    for gap, flagged in ((.3, True), (.8, False)):
        s = make([[128., 100.], [128.+18.+gap, 120.]], [[0., 1.], [0., -1.]], [(0, 1)], [60.], [1., 1.], 0., 0.)
        tr = M.truth(s, np.zeros((32, 2)))
        assert [e for e in tr["events"] if e[1] != "wall"] == []
        assert bool(tr["contact_ticks"]) is flagged and tr["projection"]["count"] == 0


def test_contact_acceleration_bound_covers_the_step():
    """The certificate for walls and other pairs uses _bound: with persistent contacts it must bound the constrained accelerations
    (normal forces included) on the whole step. A light disc wedged between two heavy discs that a spring pulls together is
    squeezed out sideways faster than any free acceleration (so the free bound alone does not cover it); fine RK4 on the step."""
    th = .07
    c, sn = math.cos(th), math.sin(th)
    x = [[100., 128.], [100.+36*c, 128.], [100.+18*c, 128.+18*sn]]
    s = make(x, np.zeros((3, 2)), [(0, 1)], [5.], [10., 10., .1], 4*mechanics.K_A, 0.)
    u = np.zeros(2)
    y = M.pack(np.array(x), np.zeros((3, 2)), 0., 0.)
    active = M._active(y, 3)
    assert active == ((0, 2), (1, 2))
    step = 1/64
    bound = M._bound(np.array(x), np.zeros((3, 2)), u, s, False, step, active)
    free = M.accel_bound(np.array(x), np.zeros((3, 2)), u, s, False, step)
    worst, yy = 0., y.copy()
    for _ in range(257):
        xx, vv, _, _ = M.unpack(yy, 3)
        a = M.constrain(xx, vv, M.accel(xx, vv, u, s, False)[0], s, False, active)[0]
        worst = max(worst, float(np.hypot(*a.T).max()))
        yy = M.rk4(yy, u, step/256, s, False, active=active)
    assert free.max() < worst <= bound.max()


# ———————————————————— 7. substep convergence and continuation ————————————————————
def test_substep_convergence_with_contacts():
    """32/64/128/256 substeps: the difference to 256 shrinks with refinement and is <= 1e-6 px at 128 on a trajectory with a
    plastic entry, persistent pressing, a release and elastic re-impacts."""
    s = make([[119., 128.], [137.01, 128.]], [[.01, 0.], [-.01, 0.]], [(0, 1)], [17.], [1., .8], .02, .03)
    u = np.zeros((32, 2)); u[:12] = [.3, .1]; u[12:18] = [-.5, 0.]
    runs = {n: M.trajectory(s, u, substeps=n)[:, :4] for n in (32, 64, 128, 256)}
    err = {n: np.abs(runs[n]-runs[256]).max() for n in (32, 64, 128)}
    assert err[128] <= 1e-6 and err[128] <= err[64]+1e-12 and err[64] <= err[32]+1e-12, err


def test_continuation_bit_identical_inside_contact():
    """The contact set is a function of the state, so continuing from a tick in the middle of a pressed phase reproduces the
    whole trajectory bit for bit (spec §3.8)."""
    s = make([[119., 128.], [137., 128.]], [[0., -.5], [0., .5]], [(0, 1)], [5.], [1., .7], mechanics.K_A, .02)
    u = np.zeros((32, 2)); u[5:15] = [.2, -.3]
    whole = M.trajectory(s, u)
    part = M.advance(whole[11], u, s, 10, 22)
    assert np.array_equal(part, whole[11:])


def test_initial_states_never_overlap():
    """v1.3: initial offsets are halved until every pair is >= INIT_GAP apart (no extra random draw)."""
    for shape in (None, "quad", "pentagon"):
        for tid in range(0, 600, 3):
            geo = M.geometry(tid, shape)
            x = geo["x0"]; n = len(x)
            assert min(math.hypot(*(x[j]-x[i])) for i in range(n) for j in range(i+1, n)) >= 2*R+M.INIT_GAP
            if geo["offset_scale"] == 1.:
                assert np.allclose(x, M.geometry(tid, shape)["x0"])


def test_m2_unchanged_by_contact_model():
    """M2 keeps its elastic-only collisions: CONTACT is off and its truth carries no contact labels."""
    m2 = core.model("forced_bodies")
    assert m2.CONTACT is False and M.CONTACT is True and M.COLLIDE is True
    s = m2.setup(5)
    assert "contact_ticks" not in m2.truth(s, np.zeros((32, 2)))


# ———————————————————— review fix1 (DSET3-F1 Codex findings) ————————————————————
def test_pair_released_inside_step_gets_no_contact_force():
    """P1-1: four discs, pair (0, 1) touching at the step start with a positive free gap acceleration (+2.8e-3 px/tick^2):
    it separates during the step. The step must match free motion (no contact force at the RK4 stages, no projection back
    to g = 0). Reference: contact-free RK4 with 1024 substeps (end gap 5.6936e-8 px; the reviewed code gave 0 after a
    5.6e-8 px projection)."""
    k = mechanics.K_A/2; wt = math.sqrt(18*8*k/.995)
    s = make([[119., 128.], [137., 128.], [173., 128.], [83., 128.]], [[0., -wt/2], [0., wt/2], [0., 0.], [0., 0.]],
             [(0, 2), (1, 3)], [50., 50.], [1., 1., 1., 1.], k, .4)
    y = M.pack(s.geometry["x0"], s.geometry["v0"], 0., 0.)
    assert M._active(y, 4) == ((0, 1),)
    log = {"projection": {"count": 0, "energy": 0., "max_dx": 0., "max_dv": 0.}}
    out = M.substep(y, np.zeros(2), 1/64, s, False, 0., [], log=log)
    ref = y.copy()
    for _ in range(1024):
        ref = M.rk4(ref, np.zeros(2), 1/64/1024, s, False)
    g_out, g_ref = gaps([out], 4)[0, 0], gaps([ref], 4)[0, 0]
    assert g_ref > 5e-8 and abs(g_out-g_ref) < 1e-11
    assert log["projection"]["count"] == 0


def test_contact_set_pair_with_tiny_approach_does_not_penetrate():
    """P2-1: a touching pair approaching at 5e-10 px/tick (inside the contact-set rate tolerance), no forces. The approach is
    stopped by a plastic impulse (loss booked into D) instead of drifting in by 5e-10 px per tick until the penetration check
    fires (the reviewed code raised at tick 3)."""
    s = make([[119., 128.], [137., 128.]], [[2.5e-10, 0.], [-2.5e-10, 0.]], [(0, 1)], [60.], [1., 1.], 0., 0.)
    tr = M.truth(s, np.zeros((32, 2)))
    assert gaps(tr["states"], 2).min() >= -mechanics.PEN_TOL
    assert abs(tr["dissipation"][-1]-.5*.5*(5e-10)**2) < 1e-25
    assert np.abs(tr["states"][-1, 4:8]).max() < 1e-15                  # relative and absolute motion stopped


def test_lcp_rejects_infeasible_points_of_badly_scaled_blocks():
    """P2-2: A = diag(1, 1e-12), q = (-1, -1). The reviewed tolerance grew with max|z| = 1e12 and accepted z = (0, 1e12),
    w = (-1, 0). The row-wise test only accepts the true solution z = (1, 1e12), w = 0."""
    A = np.diag([1., 1e-12]); q = np.array([-1., -1.])
    z = M.lcp(A, q); w = A@z+q
    assert (z >= 0).all() and (w >= -1e-9).all() and abs(z@w) <= 1e-6
    np.testing.assert_allclose(z, [1., 1e12])


def test_time_reversal_manifest_excludes_plastic_contact():
    """P2-3: plastic entry into persistent contact is irreversible, so the manifest must not claim exact time reversal for all
    gamma = 0, u = 0 trajectories; a plastic entry is recorded in contact_losses (the exclusion the manifest names)."""
    status = M.SYMMETRY_MANIFEST["time_reversal"]["status"]
    assert "plastic" in status and "contact_losses" in status
    s = make([[119., 128.], [137., 128.]], [[.01, 0.], [-.01, 0.]], [(0, 1)], [60.], [1., 1.], 0., 0.)
    tr = M.truth(s, np.zeros((32, 2)))
    assert tr["contact_losses"] and tr["dissipation"][-1] > 0


# ———————————————————— review fix2 (findings of the interrupted DSET3-F1-fix1 re-review) ————————————————————
@pytest.mark.parametrize("speed", [1e-14, 1e-13, 2e-13, 5e-12, 5e-11, 1e-10, 2e-10, 5e-10, 1e-9])
def test_tiny_approach_speeds_do_not_spin(speed):
    """A touching pair approaching at any speed up to the contact-set rate tolerance. fix1 stopped approaches faster than
    1e-13 px/tick by an impulse, but for |dg/dt| below the LCP's absolute tolerance (~1e-10) the impulse LCP returned 0, the state
    did not change and the substep retried until the event budget raised (seen at 2e-13 .. 1e-10). The impulse is now solved at
    unit scale; the step ends with the approach stopped and no penetration."""
    s = make([[119., 128.], [137., 128.]], [[speed/2, 0.], [-speed/2, 0.]], [(0, 1)], [60.], [1., 1.], 0., 0.)
    y = M.pack(s.geometry["x0"], s.geometry["v0"], 0., 0.)
    out = M.substep(y, np.zeros(2), 1/64, s, False, 0., [])
    assert gaps([out], 2)[0, 0] >= -mechanics.PEN_TOL
    assert M._rates(out, 2)[("collision", (0, 1))] >= -mechanics.APPROACH_EPS


def test_pressed_pair_resting_inside_tolerance_is_not_refined():
    """A pressed pair at rest with gap 5e-10 px (inside the contact-set tolerance 1e-9, above the release gate 1e-11). fix1 judged
    separation by the absolute end gap > 1e-11, so this pair counted as separating on every halving (8191 RK4 calls for one
    1/64-tick substep). Separation is now judged by the growth of the gap from its start level: one RK4 step suffices."""
    s = make([[119., 128.], [137.+5e-10, 128.]], [[0., 0.], [0., 0.]], [(0, 1)], [10.], [1., 1.], mechanics.K_A, 0.)
    y = M.pack(s.geometry["x0"], s.geometry["v0"], 0., 0.)
    assert M._active(y, 2) == ((0, 1),)
    calls = [0]
    orig = M.rk4

    def counting(*a, **k):
        calls[0] += 1
        return orig(*a, **k)
    M.rk4 = counting
    try:
        out = M.substep(y, np.zeros(2), 1/64, s, False, 0., [])
    finally:
        del M.rk4
    assert calls[0] <= 4
    assert abs(gaps([out], 2)[0, 0]) <= 1e-12                      # pressed: projected onto g = 0


# ———————————————————— review fix3 (DSET3-F1-fix2 re-review findings) ————————————————————
def test_lcp_zero_shortcut_uses_row_wise_tolerance():
    """fix2 review P2-1: the z = 0 shortcut used the global tolerance 1e-10 (1 + max|q|), so A = 2 I, q = (-5e-10, 5) returned 0
    (w_0 = -5e-10). Now the row-wise test also guards the shortcut: z = (2.5e-10, 0)."""
    z = M.lcp(np.diag([2., 2.]), np.array([-5e-10, 5.]))
    np.testing.assert_allclose(z, [2.5e-10, 0.], rtol=1e-12, atol=0)


@pytest.mark.parametrize("k", [0., mechanics.K_A])
@pytest.mark.parametrize("speed", [1e-12, 1e-9, 1.01e-9, 1.5e-9, 2e-9, 1e-8, 1e-6])
def test_slow_separation_is_not_a_collision(speed, k):
    """fix2 review P2-2 (present since 60c92b3): two touching discs separating at 2e-9 px/tick (just outside the contact set)
    could not be certified (margin 1e-9 px) and at the finest step their centres moved by less than one ulp, so the unchanged end
    gap counted as a crossing; zero-impulse events repeated until 'more than 64 events'. Now a separating pair at its own level
    crosses only strictly below it, and is certified with the gap round-off margin. 32 ticks: no error, no event at the start;
    without a spring the gap grows like speed * t."""
    s = make([[119., 128.], [137., 128.]], [[-speed/2, 0.], [speed/2, 0.]], [(0, 1)], [60.], [1., 1.], k, 0.)
    tr = M.truth(s, np.zeros((32, 2)))
    g = gaps(tr["states"], 2)[:, 0]
    assert g.min() >= -mechanics.PEN_TOL
    assert all(t > 1. for t, *_ in tr["events"])                 # no event at the start (k > 0: the spring brings them back later)
    if k == 0.:
        assert tr["events"] == [] and g[-1] >= .5*32*speed                                  # free separation: gap ~ speed * t (round-off at 1e-12)


# ———————————————————— review fix4 (DSET3-F1-fix3 re-review findings) ————————————————————
def test_separation_pulled_back_is_located_after_the_plateau():
    """fix3 review P2: three discs, pair (0, 1) touching and separating at 2e-9 px/tick while the springs pull it back at
    0.82 px/tick^2. The end of the finest step is below the level, but the bisection took the round-off plateau near tau = 0 as a
    crossing, so the event sat at tau = 0 with a zero impulse until the event budget raised. Now the bisection uses the same
    strict test as the end state: one plastic contact event, after which the pair rests."""
    s = make([[100., 128.], [118., 128.], [180., 128.]], [[-1e-9, 0.], [1e-9, 0.], [0., 0.]], [(0, 1), (1, 2), (0, 2)],
             [36., 60., 36.], [1., 1., 1.], mechanics.K_A, 0.)
    y = M.pack(s.geometry["x0"], s.geometry["v0"], 0., 0.)
    ev = []
    out = M.substep(y, np.zeros(2), 1/64, s, False, 0., ev)
    assert [(kind, pair) for _, kind, pair, _ in ev] == [("contact_start", (0, 1))] and ev[0][0] > 0.
    assert abs(M._rates(out, 3)[("collision", (0, 1))]) <= mechanics.ACTIVE_RATE


@pytest.mark.parametrize("speed", [2e-9, 1e-8, 1e-7, 1e-6])
def test_two_discs_separating_and_pulled_back(speed):
    """fix3 review P2, two-disc form (failing since 60c92b3): spring rest 10 px pulls a touching pair that separates slowly."""
    s = make([[119., 128.], [137., 128.]], [[-speed/2, 0.], [speed/2, 0.]], [(0, 1)], [10.], [1., 1.], mechanics.K_A, 0.)
    tr = M.truth(s, np.zeros((32, 2)))
    assert gaps(tr["states"], 2).min() >= -mechanics.PEN_TOL
    assert len(tr["events"]) == 1 and tr["events"][0][1] == "contact_start"


def test_pressed_triangle_does_not_collapse_in_infinitely_many_events():
    """Found while fixing the above (not in the review; a random three-disc stress search failed in 27 of 60 runs): three
    mutually touching discs pulled together by short springs, pair (0, 1) separating at 4.3e-6 px/tick. Each plastic impulse left
    another pair separating slightly, the springs pulled it back, and the events accumulated geometrically (inelastic collapse)
    until 'more than 64 events'. Touching pairs left separating slower than V_REST after a plastic impulse now come to rest with
    it (loss booked into D): a few events, then a held cluster, and the budget closes."""
    h = 18*math.sqrt(3)/2
    x = np.array([[119., 128.], [137., 128.], [128., 128.+h]])
    v = np.array([[-2.1552e-06, 3.1e-09], [2.1503e-06, 3.1e-09], [-2.4576e-09, 3.1e-09]])
    s = make(x, v, [(0, 1), (1, 2), (0, 2)], [8.057, 3.197, 10.213], [1.4246, .5481, 1.7111], .1684*mechanics.K_A, 0.)
    tr = M.truth(s, np.zeros((32, 2)))
    assert gaps(tr["states"], 3).min() >= -mechanics.PEN_TOL and len(tr["events"]) <= 8
    assert residual(tr) < 1e-8
    assert mechanics.V_REST < 1e-3*mechanics.V_CONTACT


# ———————————————————— review fix5 (DSET3-F1-fix4 re-review findings) ————————————————————
def test_rest_projection_never_holds_pairs_pushed_apart():
    """fix4 review P1-1: the collapse rest of fix4 zeroed every touching pair left separating slower than V_REST, with a tensile
    impulse, also where the springs push the pair apart (here: a touching triangle, all springs at rest 30 px pushing outwards,
    plastic impact of (0, 1); (0, 2) and (1, 2) leave at ~4.8e-7 px/tick and were zeroed). A pair is now rested only if its free
    relative normal acceleration pulls it back and its free excursion stays inside the contact tolerance band; here neither
    holds and both pairs keep separating. Kinetic energy loss is the plastic loss of (0, 1) alone."""
    h = 18*math.sqrt(3)/2
    x = np.array([[119., 128.], [137., 128.], [128., 128.+h]])
    v = np.array([[1e-4, 0.], [-1e-4, 0.], [0., 5.5e-7]])
    s = make(x, v, [(0, 1), (1, 2), (0, 2)], [30., 30., 30.], [1., 1., 1.], mechanics.K_A, 0.)
    out, hits, loss = M._impulses(M.pack(x, v, 0., 0.), [("collision", (0, 1))], 3, s, False, np.zeros(2))
    r = M._rates(out, 3)
    assert abs(r[("collision", (0, 1))]) < 1e-15
    assert r[("collision", (0, 2))] > 4e-7 and r[("collision", (1, 2))] > 4e-7
    assert abs(loss-.5*.5*(2e-4)**2) < 1e-18


def test_rest_projection_reviewer_triangle_keeps_separation():
    """The reviewer's fix4 counterexample: compressed springs (rest 36 px) push all three pairs apart (free g'' = +7.4
    px/tick^2); after the plastic impulse of (0, 1) the other two pairs separate at 5.5e-7 px/tick and must keep doing so (fix4
    applied -2.44e-7 tensile impulses to both)."""
    x = np.array([[100., 100.], [118., 100.], [109., 100.+9*math.sqrt(3)]])
    v = np.array([[1e-7, 0.], [-1e-7, 0.], [0., (5e-8+5e-7)/(math.sqrt(3)/2)]])
    s = make(x, v, [(0, 1), (0, 2), (1, 2)], [36.]*3, [1.]*3, mechanics.K_A, 0.)
    out, hits, loss = M._impulses(M.pack(x, v, 0., 0.), [("collision", (0, 1))], 3, s, False, np.zeros(2))
    r = M._rates(out, 3)
    assert abs(r[("collision", (0, 1))]) < 1e-15
    np.testing.assert_allclose([r[("collision", (0, 2))], r[("collision", (1, 2))]], [5.5e-7, 5.5e-7], rtol=1e-6)
    assert [p for p, *_ in hits] == [(0, 1)] and hits[0][3] > 0


# ———————————————————— review fix6 (DSET3-F1-fix5 re-review findings) ————————————————————
def test_rest_projection_counts_forces_of_pressed_neighbours():
    """fix5 review P1-1: the rest test used the free g'' only. Reviewer's four-disc state: after the plastic impulse of (0, 1),
    pair (0, 2) separates at 5.56e-7 px/tick; its free g'' is -0.112 but with the normal force of the pressed pair (0, 1) it is
    +0.982 px/tick^2, so it accelerates apart and must not be rested (fix5 applied a -2.2e-7 tensile impulse). g'' now includes
    the forces of the contacts that stay pressed (constrain over the post-impulse contact set without the candidates)."""
    x = np.array([[100., 100.], [118., 100.], [109., 100.+9*math.sqrt(3)], [215., 199.]])
    v = np.array([[1e-7, 0.], [-1e-7, 0.], [0., 5.5e-7/(math.sqrt(3)/2)], [0., 0.]])
    s = make(x, v, [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)], [38., 50., 58., 52., 42.], [.5, .625, 1.25, 1.125],
             mechanics.K_A, 0.)
    y = M.pack(x, v, 0., 0.)
    plain = M._impulses(y, [("collision", (0, 1))], 4, s, False)[0]                 # no rest projection
    out = M._impulses(y, [("collision", (0, 1))], 4, s, False, np.zeros(2))[0]
    r0, r1 = M._rates(plain, 4), M._rates(out, 4)
    assert r0[("collision", (0, 2))] > 5e-7
    assert r1[("collision", (0, 2))] == pytest.approx(r0[("collision", (0, 2))], rel=1e-9)
    np.testing.assert_array_equal(out, plain)


# ———————————————————— review fix7 (DSET3-F1-fix6 re-review findings) ————————————————————
def _fix6_case(x3, v3, lengths, masses):
    x = np.array([[100., 100.], [118., 100.], [109., 100.+9*math.sqrt(3)], x3])
    v = np.array([[1e-7, 0.], [-1e-7, 0.], [0., 5.5e-7/(math.sqrt(3)/2)], v3])
    s = make(x, v, [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3)], lengths, masses, mechanics.K_A, 0.)
    y = M.pack(x, v, 0., 0.)
    plain = M._impulses(y, [("collision", (0, 1))], 4, s, False)[0]
    out = M._impulses(y, [("collision", (0, 1))], 4, s, False, np.zeros(2))[0]
    return M._rates(plain, 4), M._rates(out, 4), plain, out


def test_rest_accounts_for_the_contact_made_by_another_returning_pair():
    """fix6 review P1 (1): two candidates, (0, 2) and (1, 2). (0, 2) returns first; its normal force then keeps (1, 2) apart, which
    leaves the band (reviewer: gap 1.33e-9 px at 5e-5 tick). fix6 rested both. The return is now verified by a local integration
    in which a returning pair joins the held contacts: (0, 2) is rested, (1, 2) is not and keeps separating; the plastic pair
    (0, 1), released under the acceleration LCP, gets no tensile impulse (unilateral row)."""
    r0, r1, _, _ = _fix6_case([65., 10.], [0., 0.], [41., 37., 47., 39., 54.], [1.8, 1.4, .5, 1.7])
    assert r0[("collision", (0, 2))] > 5e-7 and abs(r1[("collision", (0, 2))]) < 1e-15
    assert r1[("collision", (1, 2))] > 3e-7
    assert r1[("collision", (0, 1))] >= -1e-15


def test_rest_needs_a_verified_return_not_a_constant_acceleration_estimate():
    """fix6 review P1 (2): single candidate (0, 2), separating at 5.56e-7 px/tick with g'' = -3.2e-4 px/tick^2 (estimated
    excursion 4.8e-10 px, return at 3.5e-3 tick), but the force changes and the pair never returns (reviewer's reference: gap
    1.1e-9 px at 4e-3 tick). fix6 rested it with a tensile impulse. The local integration finds no return: no rest, the impulse
    equals the plain one bit for bit."""
    r0, r1, plain, out = _fix6_case([215., 199.], [-1., -1.], [38., 50., 55.15807394701205, 52., 42.], [.5, .625, 1.25, 1.125])
    assert r1[("collision", (0, 2))] > 5e-7
    np.testing.assert_array_equal(out, plain)

"""TT1: calibration and physics checks of the MuJoCo tabletop sandbox (po_jepa.tabletop).

  python tools/tabletop_calibrate.py restitution [--write]   # dampratio -> measured restitution table
  python tools/tabletop_calibrate.py checks [--out FILE]     # analytic physics checks, JSON report
  python tools/tabletop_calibrate.py divergence [--per-family 10] [--out FILE]   # 1-tick flow-map expansion
  python tools/tabletop_calibrate.py budget [--trajectories 4] [--out FILE]      # CTX budget measure (T = 1..32)

restitution: a sphere (r = 0.04 m, m = 0.2 kg) falls onto the table with normal impact speed V_IMPACT; e = (upward
speed at separation) / (downward speed at first contact), both read from the vertical velocity of the free joint.
With --write the table is written between the <restitution-table> markers of src/po_jepa/tabletop.py.
checks: see physics_checks(); each entry has the simulated value, the analytic value and the relative error.
divergence: finite-size expansion rate of the 1-tick flow map along sampled trajectories (tick_expansion), to check
the BE bound L (0.4 per tick now). Reported per family as quantiles and maximum, split into ticks with and without a
contact onset between bodies.
"""
import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa import tabletop as tt  # noqa: E402

V_IMPACT = 1.
DAMPRATIOS = (.02, .04, .06, .08, .1, .125, .15, .175, .2, .25, .3, .35, .4, .45, .5)
FAR = (.42, .42)                     # pusher parked in a corner, away from the test objects


def obj(shape="sphere", size=(.04,), mass=.2, mu=.3, roll=.001, e=.5, pos=(0., 0., .04), vel=(0., 0.), yaw=0.):
    return tt.Obj(shape, tuple(size), mass, mu, roll, e, tuple(pos), yaw, tuple(vel))


def env_of(*objects, switches=(), **kw):
    return tt.Env("custom", tuple(switches), tuple(objects), FAR, **kw)


def measure_restitution(dampratio: float, v_impact: float = V_IMPACT, radius: float = .04) -> float:
    """drop test with the pair's dampratio forced to `dampratio` (restitution field bypassed)."""
    import mujoco
    env = env_of(obj(size=(radius,), pos=(0., 0., radius+.002)))
    scene = tt.Scene(env)
    m = scene.model
    pid = [k for k in range(m.npair) if m.pair_geom2[k] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj0")
           and m.pair_geom1[k] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")][0]
    m.pair_solref[pid] = tt.solref(dampratio)
    d = scene.data()
    d.qpos[scene.pusher_q] = FAR
    q, v = scene.qadr[0], scene.vadr[0]
    d.qpos[q+2] = radius+.002
    d.qvel[v+2] = -v_impact
    m.opt.gravity[:] = 0.                       # pure normal impact, no gravity during the collision
    vin = None
    for _ in range(2000):
        mujoco.mj_step(m, d)
        if d.ncon and vin is None:
            vin = v_impact
        if vin is not None and d.ncon == 0:
            return float(d.qvel[v+2]/vin)
    raise RuntimeError("sphere did not separate")


def restitution_table():
    return [(z, round(measure_restitution(z), 6)) for z in DAMPRATIOS]


def write_table(rows):
    path = ROOT/"src/po_jepa/tabletop.py"
    text = path.read_text(encoding="utf-8")
    body = "RESTITUTION_TABLE = (\n"+"".join(f"    ({z!r}, {e!r}),\n" for z, e in rows)+")\n"
    new, k = re.subn(r"(# <restitution-table:begin>\n).*?(# <restitution-table:end>)", lambda mt: mt.group(1)+body+mt.group(2),
                     text, flags=re.S)
    if k != 1:
        raise RuntimeError("restitution markers not found")
    path.write_text(new, encoding="utf-8")


def _run(scene, d, seconds, ctrl=(0., 0.)):
    import mujoco
    out = []
    for _ in range(int(round(seconds/tt.DT))):
        d.ctrl[:] = ctrl
        mujoco.mj_step(scene.model, d)
        out.append((d.time, d.qpos.copy(), d.qvel.copy()))
    return out


def _settled(env):
    scene = tt.Scene(env)
    d = scene.data()
    scene.set_state(d, tt.initial_state(scene))
    return scene, d


def physics_checks() -> dict:
    g = tt.GRAVITY
    out = {}
    # 1 sliding box decelerates at mu g (stopping distance v0^2 / (2 mu g))
    mu, v0 = .3, .8
    env = env_of(obj("box", (.04, .04, .04), mu=mu, pos=(-.2, 0., .04), vel=(v0, 0.)))
    scene, d = _settled(env)
    x0 = d.qpos[scene.qadr[0]]
    _run(scene, d, 1.)
    out["slide_stop_distance"] = (float(d.qpos[scene.qadr[0]]-x0), v0**2/(2*mu*g))
    # 2 box on an incline steeper than its friction angle: a = g (sin a - mu cos a)
    mu, alpha = .05, math.radians(5.)
    env = env_of(obj("box", (.04, .04, .04), mu=mu, pos=(0., 0., .04)), switches=("tilt",), tilt=alpha, tilt_azimuth=0.)
    scene, d = _settled(env)
    tr = _run(scene, d, .5)
    vx = np.array([s[2][scene.vadr[0]] for s in tr]); t = np.array([s[0] for s in tr])
    a = np.polyfit(t[50:], vx[50:], 1)[0]
    out["incline_acceleration"] = (float(a), g*(math.sin(alpha)-mu*math.cos(alpha)))
    # 3 box on an incline flatter than its friction angle stays (creep over 8 s, metres; analytic 0)
    env = env_of(obj("box", (.04, .04, .04), mu=.1, pos=(0., 0., .04)), switches=("tilt",), tilt=math.radians(5.))
    scene, d = _settled(env)
    p0 = d.qpos[scene.qadr[0]:scene.qadr[0]+2].copy()
    _run(scene, d, 8.)
    out["incline_static_creep_m"] = (float(np.linalg.norm(d.qpos[scene.qadr[0]:scene.qadr[0]+2]-p0)), 0.)
    # 4 rolling sphere: a = rho g / (r (1 + 2/5)) once rolling without slip
    rho, r, v0 = .002, .04, .6
    env = env_of(obj("sphere", (r,), roll=rho, pos=(-.3, 0., r), vel=(v0, 0.)))
    scene, d = _settled(env)
    tr = _run(scene, d, 1.)
    vx = np.array([s[2][scene.vadr[0]] for s in tr]); t = np.array([s[0] for s in tr])
    sl = slice(200, 450)
    out["rolling_deceleration"] = (float(-np.polyfit(t[sl], vx[sl], 1)[0]), rho*g/(r*1.4))
    # 5 head-on collision of two spheres on a frictionless table: momentum conserved, e = sqrt(e1 e2)
    m1, m2, e1, e2 = .2, .4, .6, .4
    env = env_of(obj(mass=m1, mu=0., roll=0., e=e1, pos=(-.15, 0., .04), vel=(.6, 0.)),
                 obj(mass=m2, mu=0., roll=0., e=e2, pos=(.05, 0., .04)))
    scene, d = _settled(env)
    p_before = m1*d.qvel[scene.vadr[0]]+m2*d.qvel[scene.vadr[1]]
    _run(scene, d, .8)
    v1, v2 = d.qvel[scene.vadr[0]], d.qvel[scene.vadr[1]]
    out["collision_momentum"] = (float(m1*v1+m2*v2), float(p_before))
    out["collision_restitution"] = (float((v2-v1)/.6), math.sqrt(e1*e2))
    # 6 spring between two spheres on a frictionless table: relative oscillation omega = sqrt(k / mu_red)
    k, m1, m2 = 6., .2, .3
    env = env_of(obj(mass=m1, mu=0., roll=0., pos=(-.1, 0., .04), vel=(-.15, 0.)),
                 obj(mass=m2, mu=0., roll=0., pos=(.1, 0., .04), vel=(.1, 0.)),
                 switches=("spring",), spring_k=k, spring_rest=.2)
    scene, d = _settled(env)
    tr = _run(scene, d, 4.)
    sep = np.array([s[1][scene.qadr[1]]-s[1][scene.qadr[0]] for s in tr])-.2
    t = np.array([s[0] for s in tr])
    zc = t[1:][(sep[:-1] < 0) & (sep[1:] >= 0)]
    out["spring_period"] = (float(np.mean(np.diff(zc))), 2*math.pi/math.sqrt(k/(m1*m2/(m1+m2))))
    # 7 free pusher tracks the commanded velocity
    env = env_of(obj(pos=(.3, -.3, .04)))
    scene = tt.Scene(env); d = scene.data()
    d.qpos[scene.pusher_q] = (-.3, 0.)
    _run(scene, d, .25, ctrl=(.4, 0.))
    out["pusher_velocity"] = (float(d.qvel[scene.pusher_v[0]]), .4)
    # 8 drop restitution of a sampled value through dampratio_for (calibration round trip)
    e = .55
    out["restitution_round_trip"] = (measure_restitution(tt.dampratio_for(e)), e)
    report = {}
    for name, (sim, ref) in out.items():
        report[name] = dict(simulated=sim, analytic=ref, rel_error=abs(sim-ref)/abs(ref) if ref else abs(sim))
    return report


DIV_DELTA = .002                     # m, size of the finite perturbation
DIV_DIRECTIONS = 8                   # random directions per tick


def _object_xy(scene, d):
    return np.concatenate([np.concatenate([d.qpos[a:a+2], tt.PERIOD*d.qvel[v:v+2]])
                           for a, v in zip(scene.qadr, scene.vadr)])


def tick_expansion(scene, state, cmd, g, delta=DIV_DELTA, k=DIV_DIRECTIONS):
    """finite-size expansion of the 1-tick flow map at `state` with constant ctrl `cmd`. Perturb the objects' planar
    state y = (x, y, T vx, T vy per object; T = PERIOD) by delta along k random unit directions, run one tick, and return
    (max over directions of log(|y'(T) - y(T)| / delta) for directions over the full y,
     the same for directions that move positions only and output positions only).
    The pusher is not perturbed. Free inertial drift gives log((1+sqrt 5)/2) = 0.481 for the first number and 0 for
    the second."""
    import mujoco
    m = scene.model
    d = scene.data()

    def run(dy):
        scene.set_state(d, state)
        for i, (a, v) in enumerate(zip(scene.qadr, scene.vadr)):
            d.qpos[a:a+2] += dy[4*i:4*i+2]
            d.qvel[v:v+2] += dy[4*i+2:4*i+4]/tt.PERIOD
        mujoco.mj_forward(m, d)
        for _ in range(tt.SUBSTEPS):
            d.ctrl[:] = cmd
            mujoco.mj_step(m, d)
        return _object_xy(scene, d)

    n = scene.env.n
    base = run(np.zeros(4*n))
    pos = np.zeros(4*n, dtype=bool)
    for i in range(n):
        pos[4*i:4*i+2] = True
    full, ponly = [], []
    for _ in range(k):
        e = g.standard_normal(4*n); e /= np.linalg.norm(e)
        full.append(np.linalg.norm(run(delta*e)-base)/delta)
        e = g.standard_normal(4*n)*pos; e /= np.linalg.norm(e)
        ponly.append(np.linalg.norm((run(delta*e)-base)[pos])/delta)
    return math.log(max(full)), math.log(max(ponly))


def divergence(per_family: int = 10, families=tt.FAMILIES) -> dict:
    out = {}
    for fam in families:
        rates, pos_rates, contact = [], [], []
        for tid in range(per_family):
            env = tt.dataset_env(tid, fam)          # TT6: the dataset trajectory (accepted attempt)
            u = tt.default_actions(tid, env)
            scene, states, rec = tt.trajectory(env, u)
            g = np.random.default_rng([1703, tid])
            n = env.n
            touch = {int(t) for t, _, a, b in rec["contact_onsets"] if a < n and b <= n}  # body-body or pusher onsets
            for k in range(tt.TICKS):
                r_full, r_pos = tick_expansion(scene, states[k+1], tt.SPEED*u[k], g)
                rates.append(r_full); pos_rates.append(r_pos); contact.append(k in touch)
        c = np.array(contact)

        def q(x):
            return dict(count=int(x.size), median=float(np.median(x)), p95=float(np.quantile(x, .95)),
                        p99=float(np.quantile(x, .99)), max=float(x.max())) if x.size else dict(count=0)
        out[fam] = {name: dict(all=q(r), contact_ticks=q(r[c]), free_ticks=q(r[~c]))
                    for name, r in (("planar_state", np.array(rates)), ("position", np.array(pos_rates)))}
    return dict(units=f"log(expansion) per {tt.PERIOD:g} s tick", delta_m=DIV_DELTA, directions=DIV_DIRECTIONS,
                per_family=per_family,
                note=("finite-size (2 mm) expansion of the objects' planar state over one tick. planar_state: "
                      "(position, PERIOD*velocity), free inertial drift alone gives 0.481; position: position "
                      "perturbation -> position, free drift gives 0. contact_ticks: a body-body or pusher-body "
                      "contact begins in the tick. Infinitesimal Jacobians (mjd_transitionFD) are not used: frictional "
                      "stick/slip makes them meaningless (log sigma up to ~200)."),
                families=out)

BUDGET_DURATIONS = (1, 2, 4, 8, 32)
BUDGET_DELTAS = (1e-2, 1e-4, 1e-6)   # perturbation size in standardized units; a rate that grows like log(1/delta)/T as
                                     # delta shrinks means the flow jumps there (contact events)


def _planar(scene, d):
    return np.concatenate([np.concatenate([d.qpos[a:a+2], d.qvel[v:v+2]]) for a, v in zip(scene.qadr, scene.vadr)])


def _run_window(scene, state, u, start, ticks, dy=None):
    """objects' planar state (x, y, vx, vy per object) after `ticks` ticks from the full state at tick `start`, with the
    planar state displaced by dy (physical units)."""
    import mujoco
    m = scene.model
    saved = (m.opt.tolerance, m.opt.ls_tolerance, m.opt.iterations)
    # a fully converged solver: with the production tolerance, solver noise alone gives gains of e^4 per tick at 1e-6
    m.opt.tolerance, m.opt.ls_tolerance, m.opt.iterations = 0., 0., 500
    try:
        return _run_ticks(scene, state, u, start, ticks, dy)
    finally:
        m.opt.tolerance, m.opt.ls_tolerance, m.opt.iterations = saved


def _run_ticks(scene, state, u, start, ticks, dy):
    import mujoco
    m = scene.model
    d = scene.data()
    scene.set_state(d, state)
    if dy is not None:
        for i, (a, v) in enumerate(zip(scene.qadr, scene.vadr)):
            d.qpos[a:a+2] += dy[4*i:4*i+2]
            d.qvel[v:v+2] += dy[4*i+2:4*i+4]
        mujoco.mj_forward(m, d)
    for k in range(start, start+ticks):
        for _ in range(tt.SUBSTEPS):
            d.ctrl[:] = tt.SPEED*u[k]
            mujoco.mj_step(m, d)
    return _planar(scene, d)


def budget_rates(trajectories: int = 4, directions: int = 6, families=tt.FAMILIES, seed: int = 1703) -> dict:
    """the CTX expansion-budget measure (Jerry 2026-12-15 11:06; tools/lyapunov_budget.py on the CTX branch) for the
    tabletop: state = objects' planar position and velocity, each coordinate type (x, y, vx, vy) divided by its standard
    deviation pooled over the objects and sampled trajectories of the family (frames 0..32 of the dataset); rate of a T-tick window starting at tick k = log(gain)/T with
    gain = max over `directions` random unit directions of |F_T(q + delta e) - F_T(q)| / delta in standardized units.
    Finite-size instead of central-difference Jacobians, at three delta, with a fully converged solver (tolerance 0) for
    the base and the perturbed runs alike. Trajectories: evenly spaced ids 0, 100, 200, ... of each family, as in lyapunov_budget.py."""
    out = {}
    for fam in families:
        paths = []
        for i in range(trajectories):
            tid = i*100
            env = tt.dataset_env(tid, fam)          # TT6: the dataset trajectory (accepted attempt)
            u = tt.default_actions(tid, env)
            scene, states, rec = tt.trajectory(env, u)
            plan = np.concatenate([rec["obj_pos"][1:, :, :2], rec["obj_vel"][1:, :, :2]], axis=2).reshape(33, -1)
            paths.append((tid, env, u, scene, states, plan))
        res = {f"delta_{dl:g}": {f"T{T}": [] for T in BUDGET_DURATIONS} for dl in BUDGET_DELTAS}
        # standard deviation of each coordinate type (x, y, vx, vy), pooled over the objects and sampled trajectories of
        # the family (the number of objects varies, so per-object coordinates cannot be pooled across trajectories)
        pooled = np.concatenate([plan.reshape(33, -1, 4).reshape(-1, 4) for *_, plan in paths])
        sd4 = pooled.std(0)
        for tid, env, u, scene, states, plan in paths:
            sd = np.tile(sd4, env.n)
            g = np.random.default_rng([seed, tid])
            for T in BUDGET_DURATIONS:
                for k in range(0, 33-T):
                    base = _run_window(scene, states[k+1], u, k, T)
                    for dl in BUDGET_DELTAS:
                        gain = 0.
                        for _ in range(directions):
                            e = g.standard_normal(plan.shape[1]); e /= np.linalg.norm(e)
                            out_k = _run_window(scene, states[k+1], u, k, T, dy=dl*e*sd)
                            gain = max(gain, np.linalg.norm((out_k-base)/sd)/dl)
                        res[f"delta_{dl:g}"][f"T{T}"].append(math.log(max(gain, 1e-300))/T)
        fam_out = {}
        for key, per_t in res.items():
            fam_out[key] = {}
            for T, r in per_t.items():
                a = np.asarray(r)
                fam_out[key][T] = dict(windows=int(a.size), max=float(a.max()), p95=float(np.quantile(a, .95)),
                                       median=float(np.median(a)), fraction_over_0_4=float((a > .4).mean()))
        out[fam] = fam_out
    return dict(rule="L = max(0.4, 1.2 x max T8 rate over the training data) (Jerry 2026-12-15 11:06)",
                coordinates="objects' planar (x, y, vx, vy), each type standardized by its std pooled over the family",
                trajectories=trajectories, directions=directions, deltas=list(BUDGET_DELTAS), families=out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("restitution"); a.add_argument("--write", action="store_true")
    b = sub.add_parser("checks"); b.add_argument("--out")
    c = sub.add_parser("divergence"); c.add_argument("--per-family", type=int, default=10); c.add_argument("--out")
    e = sub.add_parser("budget"); e.add_argument("--trajectories", type=int, default=4)
    e.add_argument("--directions", type=int, default=6); e.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "restitution":
        rows = restitution_table()
        for z, e in rows:
            print(f"dampratio {z:.2f}  e_measured {e:.4f}  e_linear {math.exp(-math.pi*z/math.sqrt(1-z*z)):.4f}")
        for z in (.1, .2, .3):
            print(f"dampratio {z}: e at impact .3/.6/1/1.5/2 m/s =",
                  " ".join(f"{measure_restitution(z, v):.3f}" for v in (.3, .6, 1., 1.5, 2.)))
        if args.write:
            write_table(rows)
            print("written to src/po_jepa/tabletop.py")
    elif args.cmd == "budget":
        rep = budget_rates(args.trajectories, args.directions)
        text = json.dumps(rep, indent=1)
        print(text)
        if args.out:
            pathlib.Path(args.out).write_text(text, encoding="utf-8")
    elif args.cmd == "divergence":
        rep = divergence(args.per_family)
        text = json.dumps(rep, indent=1)
        print(text)
        if args.out:
            pathlib.Path(args.out).write_text(text, encoding="utf-8")
    else:
        rep = physics_checks()
        text = json.dumps(rep, indent=1)
        print(text)
        if args.out:
            pathlib.Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

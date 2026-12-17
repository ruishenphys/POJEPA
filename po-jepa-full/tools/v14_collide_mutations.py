"""V14-collide-table mutation check (project rule: 10-15 deliberate faults in code that changes experiment numbers; only the
related test file runs). Usage (from po-jepa-full/): python tools/v14_collide_mutations.py  → one KILLED / SURVIVED line each.
Covers the v1.4 collision rows of physlaw.schedule, protocol "v1.4" of physlaw.collisions and BouncingBalls.v14(). Each file
is restored."""
import os
import pathlib
import subprocess
import sys

SC, COL, SO = "src/po_jepa/physlaw/schedule.py", "src/po_jepa/physlaw/collisions.py", "src/po_jepa/second_order.py"
M = [
    # schedule: config, floor formulas, rows
    (SC, '"unequal_collisions": {"g0": 2.8, "speed": (6., 10.)},', '"unequal_collisions": {"g0": 2.8, "speed": (5., 9.)},'),
    (SC, "M3_KAPPA = ((4, 1.), (8, .988), (16, .853), (32, .6))", "M3_KAPPA = ((4, 1.), (8, .988), (16, .853), (32, .853))"),
    (SC, "f = _ceil01(max(V14_FLOOR_MIN, 3.*sigma/(kappa*g0*L*(L/2.+16.))))",
         "f = _ceil01(max(V14_FLOOR_MIN, 3.*sigma/(kappa*g0*L*(L/2.+8.))))"),
    (SC, "        if f <= .5:\n            out[L] = f\n    return out\n\n\ndef bb_floors",
         "        out[L] = min(f, .5)\n    return out\n\n\ndef bb_floors"),
    (SC, "    scale = sigma/BB_FLOOR_SIGMA*BB_FLOOR_DRIVE/drive_lo", "    scale = sigma/BB_FLOOR_SIGMA"),
    (SC, "BB_FLOOR_RAW.get(L, V14_FLOOR_MIN)*scale", "BB_FLOOR_RAW.get(L, V14_FLOOR_MIN/scale)*scale"),
    (SC, 'V14_SETTLE["unequal_collisions"] = (12, 16)', 'V14_SETTLE["unequal_collisions"] = (12, 18)'),
    (SC, '        "unequal_collisions": SystemSchedule((.35, .05, .10, .30, 0., .20), ("range", (8, 16)), (4, 12), (16, 32),\n'
         '                                             settle=st["unequal_collisions"], gap=st["unequal_collisions"],',
         '        "unequal_collisions": SystemSchedule((.35, .05, .10, .30, 0., .20), ("range", (8, 16)), (4, 12), (16, 32),\n'
         '                                             settle=st["unequal_collisions"], gap=(4, 12),'),
    (SC, '        "bouncing_balls": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (8, 16)), (4, 12), (16, 32),',
         '        "bouncing_balls": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (8, 16)), (8, 12), (16, 32),'),
    # collisions: protocol v1.4 plumbing
    (COL, "                            x[k], v[k] = _back(xc[k], vc[k], float(t_c[q]), u, r[k], self.G0)",
          "                            x[k], v[k] = _back(xc[k], vc[k], float(t_c[q]), u, r[k])"),
    (COL, "        y, w = _fly(y, w, g0*u[k], frac, r)", "        y, w = _fly(y, w, G0*u[k], frac, r)"),
    (COL, "            con = self._contact_pair(draws[q], r[i], r[j], float(b_frac[q]), self.speed)",
          "            con = self._contact_pair(draws[q], r[i], r[j], float(b_frac[q]))"),
    (COL, "        x_un, v_un = self._unaimed(unaimed_block, radii, n, self.speed)",
          "        x_un, v_un = self._unaimed(unaimed_block, radii, n)"),
    (COL, '                                               else v13_plan(trajectory_id, SCHEDULE_VERSION[self.protocol]))',
          '                                               else v13_plan(trajectory_id))'),
    (COL, "    suffix = schedule.continue_protocol(NAME, sch.cls, previous, core.rng(NAME, trajectory_id, core.STREAM_ACTION_SUFFIX), H,\n"
          "                                        **kw)",
          "    suffix = schedule.continue_protocol(NAME, sch.cls, previous, core.rng(NAME, trajectory_id, core.STREAM_ACTION_SUFFIX), H)"),
    # bouncing balls
    (SO, "        v0 = self.V0*self.v0_scale\n", "        v0 = self.V0*self.v0_scale**.5\n"),
    ("src/po_jepa/variants.py", '"drag": (.2, (0., 1.)), "drive": (1., (.25, 6.4))},', '"drag": (.2, (0., 1.)), "drive": (1., (.25, 4.))},'),
]

if __name__ == "__main__":
    env = {**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "1"}
    only = sys.argv[1:]
    for j, (f, a, b) in enumerate(M):
        if only and str(j) not in only:
            continue
        p = pathlib.Path(f); t = p.read_text(encoding="utf-8")
        assert t.count(a) == 1, (j, a)
        p.write_text(t.replace(a, b), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                                "tests/test_v14_collide_table.py"], capture_output=True, text=True, env=env)
            print("KILLED" if r.returncode else "SURVIVED", j, b.splitlines()[0][:90], flush=True)
        finally:
            p.write_text(t, encoding="utf-8")

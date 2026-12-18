"""V14-collide-table mutation check (project rule: 10-15 deliberate faults in code that changes experiment numbers; only the
related test file runs). Usage (from po-jepa-full/): python tools/v14_collide_mutations.py  → one KILLED / SURVIVED line each.
Covers the v1.4 collision rows of physlaw.schedule, protocol "v1.4" of physlaw.collisions, BouncingBalls.v14() and the
post-generation acceptance (collisions accept / retry streams, tools/v14_collide_accept.py bouncing-ball model). Each file
is restored."""
import os
import pathlib
import signal
import subprocess
import sys

SC, COL, SO = "src/po_jepa/physlaw/schedule.py", "src/po_jepa/physlaw/collisions.py", "src/po_jepa/second_order.py"
M = [
    # schedule: config, floor formulas, rows
    (SC, '"unequal_collisions": {"g0": 1.4, "speed": (3., 7.)},', '"unequal_collisions": {"g0": 1.4, "speed": (3., 8.)},'),
    (SC, "M3_KAPPA = ((4, .6), (8, .5), (16, .25), (32, .15))", "M3_KAPPA = ((4, .6), (8, .5), (16, .25), (32, .25))"),
    (SC, "f = _ceil01(max(V14_FLOOR_MIN, V14_FLOOR_MARGIN*3.*sigma/(kappa*g0*L*(L/2.+16.))))",
         "f = _ceil01(max(V14_FLOOR_MIN, 3.*sigma/(kappa*g0*L*(L/2.+16.))))"),
    (SC, "        if f <= .5:\n            out[L] = f\n    return out\n\n\ndef bb_floors",
         "        out[L] = min(f, .5)\n    return out\n\n\ndef bb_floors"),
    (SC, "V14_FLOOR_MARGIN*3.*sigma/(drive_lo*raw)*1.1**", "V14_FLOOR_MARGIN*3.*sigma/raw*1.1**"),
    (SC, "        raw = BB_FLOOR_RAW[min(L, 16)]", "        raw = BB_FLOOR_RAW[min(L, 15)]"),
    (SC, "sigma = V14_SIGMA if sigma is None else float(sigma)\n    g0 =", "sigma = 1.2 if sigma is None else float(sigma)\n    g0 ="),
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
    (COL, "                self._plan_cache[key] = v13_plan(trajectory_id, SCHEDULE_VERSION[self.protocol])\n",
          "                self._plan_cache[key] = v13_plan(trajectory_id)\n"),
    (COL, "    suffix = schedule.continue_protocol(NAME, sch.cls, previous, srng(core.STREAM_ACTION_SUFFIX), H,\n"
          "                                        **{k: v for k, v in kw.items() if k == \"version\"})",
          "    suffix = schedule.continue_protocol(NAME, sch.cls, previous, srng(core.STREAM_ACTION_SUFFIX), H)"),
    # bouncing balls
    (SO, "        v0 = self.V0*self.v0_scale\n", "        v0 = self.V0*self.v0_scale**.5\n"),
    # post-generation acceptance (tests/test_v14_collide_accept.py)
    (COL, "        if a == 0:\n            return core.rng(self.name, trajectory_id, stream)\n",
          "        if a >= 0:\n            return core.rng(self.name, trajectory_id, stream)\n"),
    (COL, "            retry_entropy(core.entropy(self.name, trajectory_id, stream), a))))",
          "            retry_entropy(core.entropy(self.name, trajectory_id, core.STREAM_INIT), a))))"),
    (COL, "                                                 lambda stream: self._rng(trajectory_id, stream), cls)",
          "                                                 lambda stream: self._rng(trajectory_id, stream), None)"),
    (COL, "        g = (core.rng(self.name, pid, core.STREAM_PARAM) if worlds is not None\n",
          "        g = (core.rng(self.name, pid, core.STREAM_PARAM) if True\n"),
    (COL, "        if self.attempt_of(trajectory_id):\n            key = key+((\"attempt\", self.attempt_of(trajectory_id)),)\n", ""),
    (COL, "            Ya = X[a+1:w+2]\n            d = np.linalg.norm(Ya[1:, :2*n]", "            Ya = X[a:w+1]\n            d = np.linalg.norm(Ya[1:, :2*n]"),
    # (zeroing [a, b+1) instead of [a, b) is equivalent on the v1.4 row: no two non-zero M3 segments abut in ids 36000-36999)
    (COL, "                else:\n                    out[\"cut_fail\"] += 1\n", "                else:\n                    pass\n"),
    (COL, "            full = b+after <= H\n", "            full = b+after < H\n"),
    (COL, "reshape(-1, n, 2), axis=-1).max()\n            full", "reshape(-1, n, 2), axis=-1).mean()\n            full"),
    (COL, "            if not res[\"fail\"]:\n", "            if not res[\"fail\"] or a == 0:\n"),
    (COL, "                meta[\"attempt\"] = self.attempt_of(trajectory_id)", "                meta[\"attempt\"] = 0"),
    ("tools/v14_collide_accept.py", "        return B.tick(q, np.zeros(2), p)", "        return q"),
    ("tools/v14_collide_accept.py", "u[j]*np.sign(x[j]) > .5*np.hypot(*u)", "u[j]*np.sign(x[j]) < -.5*np.hypot(*u)"),
    ("tools/v14_collide_accept.py", '    return {"restitution": (.6, .95, False), "drag": (float(k["drag"][0]), float(k["drag"][1]), False),',
     '    return {"restitution": (.5, .95, False), "drag": (float(k["drag"][0]), float(k["drag"][1]), False),'),
    ("tools/v14_collide_accept.py", "        return BB_PX*q[..., :2*BB_N]", "        return q[..., :2*BB_N]"),
]

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # a killed run still restores the mutated file (finally)
    env = {**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "1"}
    only = sys.argv[1:]
    base = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_v14_collide_table.py",
                           "tests/test_v14_collide_accept.py"], capture_output=True, text=True, env=env)
    assert base.returncode == 0, "the unmutated tests must pass first:\n"+base.stdout[-2000:]
    for j, (f, a, b) in enumerate(M):
        if only and str(j) not in only:
            continue
        p = pathlib.Path(f); t = p.read_text(encoding="utf-8")
        assert t.count(a) == 1, (j, a)
        p.write_text(t.replace(a, b), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                                "tests/test_v14_collide_table.py", "tests/test_v14_collide_accept.py"], capture_output=True, text=True, env=env)
            killed = r.returncode == 1 and " failed" in r.stdout          # a real test failure, not an import / collection error
            print("KILLED" if killed else ("ERROR" if r.returncode else "SURVIVED"), j, (b.splitlines() or ["(deleted) "+a.splitlines()[0].strip()])[0][:90], flush=True)
        finally:
            p.write_text(t, encoding="utf-8")

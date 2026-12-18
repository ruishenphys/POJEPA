"""V14-new mutation check (project rule: 10-15 deliberate faults in code that changes experiment numbers; only the related test
file runs). Usage (from po-jepa-full/): python tools/v14_new_mutations.py  → one KILLED / SURVIVED line per mutation.
Covers the three new generators of physlaw.textbook_scenes and their registration in physlaw.core. Each file is restored."""
import os
import pathlib
import subprocess
import sys

F = "src/po_jepa/physlaw/textbook_scenes.py"
M = [
    (F, "grav = np.array([[0., -g]]); drag = -gamma*v; act", "grav = np.array([[0., -g]]); drag = -.5*gamma*v; act"),
    (F, "act = self.G0*np.asarray(u, dtype=np.float64)[None]", "act = self.G0*np.asarray(u, dtype=np.float64)[None]/2."),
    (F, "        p_diss = float(gamma*(v[0]@v[0]))\n", "        p_diss = float(gamma*abs(v[0]).sum())\n"),
    (F, "        return setup.params[\"g\"]*np.asarray(states)[:, 1]", "        return setup.params[\"g\"]*np.asarray(states)[:, 1]*1.01"),
    (F, "        x = g.uniform(self.X_LO, self.X_HI); y = g.uniform(self.Y_LO, self.Y_HI)",
        "        y = g.uniform(self.Y_LO, self.Y_HI); x = g.uniform(self.X_LO, self.X_HI)"),
    (F, "        spring = -k*d-np.array([kx*d[0], 0.])", "        spring = -k*d-np.array([kx*d[0], kx*d[1]])"),
    (F, "        drag = -gamma*m*v[0]\n", "        drag = -gamma*v[0]\n"),
    (F, "        a = ((spring+drag+act)/m)[None]", "        a = ((spring+drag)/m+act)[None]"),
    (F, "        return .5*setup.params[\"k\"]*(d**2).sum(-1)", "        return .5*setup.params[\"k\"]*(d**2)[:, 0]*2."),
    (F, "        return np.full(1, (P+Q*float(np.hypot(*v[0])))/(1.-Q*h))", "        return np.full(1, P)"),
    (F, "        edges = ((0, 1), (1, 2))", "        edges = ((0, 1), (1, 2), (0, 2))"),
    (F, "        p = np.array([[-L[0], 0.], [0., 0.], [-L[1]*math.cos(phi), side*L[1]*math.sin(phi)]])",
        "        p = np.array([[-L[0], 0.], [0., 0.], [L[1]*math.cos(phi), side*L[1]*math.sin(phi)]])"),
    (F, "        r = self.OFFSET*math.sqrt(g.random()); a = g.uniform(0., 2*math.pi)",
        "        r = self.OFFSET*math.sqrt(g.random()); a = g.uniform(0., math.pi)"),
    ("src/po_jepa/physlaw/core.py", '         "projectile", "spring_oscillator", "open_chain")',
     '         "spring_oscillator", "projectile", "open_chain")'),
    (F, '    "open_chain": {"physics_system": "vibration", "system_order": 7, "scene_order": 4},',
        '    "open_chain": {"physics_system": "vibration", "system_order": 7, "scene_order": 3},'),
]
# Second batch (indices 15-22): the registered v1.4 rows and the batched integrators of tools/v14_new_learnability.py.
SC, NLF = "src/po_jepa/physlaw/schedule.py", "tools/v14_new_learnability.py"
M += [
    (SC, '"projectile": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (4, 12))',
         '"projectile": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (4, 13))'),
    (SC, '"spring_oscillator": _floors(((2, .33),', '"spring_oscillator": _floors(((2, .30),'),
    (SC, '"open_chain": (4, 5)}', '"open_chain": (4, 6)}'),
    (NLF, 'a = -P["gamma"][:, None, None]*v+m.G0*u[:, None, :]', 'a = P["gamma"][:, None, None]*v+m.G0*u[:, None, :]'),
    (NLF, 'a = -P["gamma"][:, None, None]*v+m.G0*u[:, None, :]', 'a = -P["gamma"][:, None, None]*v+.5*m.G0*u[:, None, :]'),
    (NLF, 'return (-P["k"][:, None, None]*(x-peg)+', 'return (-P["k"][:, None, None]*(x+peg)+'),
    (NLF, 'F[:, 0] += m.F0*u', 'F[:, 1] += m.F0*u'),
    (NLF, 'v = np.where(below | above, -v, v)', 'v = np.where(below, -v, v)'),
]
# Third batch (indices 23-28): visibility-audit registration (gain card option A, 100 % end-point floors x 1.2, settle).
M += [
    (F, "    G0 = 3.  ", "    G0 = 2.5 "),
    (SC, '"projectile": SystemSchedule((.30, .10, .15, .20, 0., .25), ("range", (4, 12))',
         '"projectile": SystemSchedule((.30, .10, .10, .25, 0., .25), ("range", (4, 12))'),
    (SC, "(3, .22), (4, .28), (5, .15)", "(3, .22), (4, .18), (5, .15)"),
    (NLF, "MARGIN = 1.2 ", "MARGIN = 1.1 "),
    (NLF, "fin[L] = math.ceil(v*margin*100-1e-9)/100", "fin[L] = round(v*margin, 2)"),
    (SC, '"projectile": (1, 4), "spring_oscillator"', '"projectile": (1, 5), "spring_oscillator"'),
]
# Fourth batch (indices 29-33): Codex V14-new review fixes (wall-blocked exclusion, free-space stepper, overlap, wall contact).
M += [
    (NLF, "keep &= ~(cand & (fb >= line))", "keep &= ~cand"),
    (NLF, "    if not walls:\n        return x, v\n", "    if False:\n        return x, v\n"),
    (NLF, "clean = ~(ov_hist | ov_branch)", "clean = ~ov_hist"),
    (NLF, "return np.min(np.stack(gaps, -1), -1) < 0.", "return np.min(np.stack(gaps, -1), -1) < -1."),
    (F, """        return {"shm_period": free and not walls, "isotropy": not walls,""",
        """        walls = any(t0 <= e[0] < t0+T and e[1] == "wall" for e in truth["events"])
        return {"shm_period": free and not walls, "isotropy": not walls,"""),
]
# Fifth batch (indices 34-38): Codex V14-new-fix1 re-review (substep overlap, clean percentiles, source schedule).
M += [
    (NLF, "                ov |= _gap_negative(x1, r) | _may_touch(x, v, a, x1, v1, a1, h, r, bounced)\n", "                ov |= False\n"),
    (NLF, '    out = {"t_line": pct(tl[clean]),', '    out = {"t_line": pct(tl),'),
    (NLF, '        out["t_first_peak_springs"] = pct(tfs[clean])', '        out["t_first_peak_springs"] = pct(tfs)'),
    (NLF, "flag[:, t+1] = flag[:, t] | model.step.last_overlap | overlap(", "flag[:, t+1] = flag[:, t] | overlap("),
    (NLF, "        S.SYSTEMS_V14[name] = source_row\n", "        pass\n"),
]
# Sixth batch (indices 39-41): Codex V14-new-fix2 re-review (settle caller mask, in-substep graze bound).
M += [
    (NLF, "    clean = ~(ov_hist | ov_branch)", "    clean = ~ov_branch"),
    (NLF, "            out |= chord < 2*r+A*h*h/8\n", "            out |= chord < 2*r\n"),
    (NLF, "            out |= bounced & near\n", "            pass\n"),
]
# Seventh batch (indices 42-43): Codex V14-new-fix3 re-review (reflection flag generated and passed through the stepper).
M += [
    (NLF, "        bounced |= (below | above).any(-1).any(-1)\n", "        bounced |= False\n"),
    (NLF, "                x1, v1 = _rk4_walls(x, v, acc, h, r, walls, bounced)\n", "                x1, v1 = _rk4_walls(x, v, acc, h, r, walls)\n"),
]

def _run(env):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_v14_new_scenes.py"],
                       capture_output=True, text=True, env=env)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return r.returncode, tail


if __name__ == "__main__":
    # Codex V14-new P2-3: the unmutated baseline must pass with tests collected; a mutation counts as KILLED only when pytest
    # exits 1 with a failed test; exit codes 2-5 (interrupted, internal error, usage error, nothing collected) are ERROR.
    env = {**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "1"}
    only = sys.argv[1:]
    code, tail = _run(env)
    if code != 0 or " passed" not in tail:
        sys.exit(f"baseline does not pass: exit {code}: {tail}")
    print("BASELINE", tail, flush=True)
    for j, (f, a, b) in enumerate(M):
        if only and str(j) not in only:
            continue
        p = pathlib.Path(f); t = p.read_text(encoding="utf-8")
        assert t.count(a) == 1, a
        p.write_text(t.replace(a, b), encoding="utf-8")
        try:
            code, tail = _run(env)
            verdict = "KILLED" if code == 1 and " failed" in tail else ("SURVIVED" if code == 0 else "ERROR")
            print(verdict, j, b.splitlines()[0][:80], "|", tail, flush=True)
        finally:
            p.write_text(t, encoding="utf-8")

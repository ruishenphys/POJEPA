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
    (SC, '"open_chain": SystemSchedule((.30+.15, .10, 0., .20, 0., .25)', '"open_chain": SystemSchedule((.30, .10, .15, .20, 0., .25)'),
    (SC, "(4, .18), (5, .29), (6, .20)", "(4, .18), (5, .19), (6, .20)"),
    (NLF, "MARGIN = 1.2 ", "MARGIN = 1.1 "),
    (NLF, "fin[L] = math.ceil(v*margin*100-1e-9)/100", "fin[L] = round(v*margin, 2)"),
    (SC, '"projectile": (1, 4), "spring_oscillator"', '"projectile": (1, 5), "spring_oscillator"'),
]

if __name__ == "__main__":
    env = {**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "1"}
    only = sys.argv[1:]
    for j, (f, a, b) in enumerate(M):
        if only and str(j) not in only:
            continue
        p = pathlib.Path(f); t = p.read_text(encoding="utf-8")
        assert t.count(a) == 1, a
        p.write_text(t.replace(a, b), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_v14_new_scenes.py"],
                               capture_output=True, text=True, env=env)
            print("KILLED" if r.returncode else "SURVIVED", j, b.splitlines()[0][:80], flush=True)
        finally:
            p.write_text(t, encoding="utf-8")

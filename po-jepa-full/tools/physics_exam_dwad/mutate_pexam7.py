"""Deliberate-break check for PEXAM7 (38 mutations of src/po_jepa/physics_exam_inputs.py): each must make tests/test_pexam7_inputs.py fail."""
import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PR = REPO / "src/po_jepa/physics_exam_inputs.py"
M = [
    ("return np.linalg.norm((pred[:, 1]-pred[:, 0])-(truth[:, 1]-truth[:, 0]), axis=-1)", "return np.linalg.norm(pred[:, 1]-truth[:, 1], axis=-1)"),
    ("        return np.linalg.norm(pred[:, 0]-truth[:, 0], axis=-1)", "        return np.linalg.norm(pred[:, 1]-truth[:, 1], axis=-1)"),
    ("order = np.array([pos[(int(a), int(b))] for a, b in pack.wins])", "order = np.arange(len(wins))"),
    ("rows = [np.ones(n)]+[np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64) for _ in range(draws)]",
     "rows = [np.ones(n)]+[rng.multinomial(n, np.full(n, 1./n)).astype(np.float64) for _ in range(draws)]"),
    ("D = np.tensordot(w, pack.tsum(np.moveaxis(r[\"d\"][:, :, :, t], 2, 0)), 1)/M[:, None, None]",
     "D = np.tensordot(w, pack.tsum(np.moveaxis(r[\"d\"][:, :, :, t]/r[\"m\"][None, None, :, t], 2, 0)), 1)/(w@pack.tsum(np.ones(len(pack.wins))))[:, None, None]"),
    ("Es = (E-F[:, None, None])/den[:, None, None]", "Es = E/S[:, None, None]"),
    ("        out[\"estar\"] = (w@pack.tsum(np.asarray(err, np.float64))-F)/den", "        out[\"estar\"] = (w@pack.tsum(np.asarray(err, np.float64)))/S"),
    ("            if adm[k]:\n                c = pt.cell_pass(", "            if adm.any():\n                c = pt.cell_pass("),
    ("st[\"estar\"][1:], float(st[\"theta\"][name][0]), st[\"theta\"][name][1:])", "st[\"estar\"][1:], float(st[\"theta\"][name][0]), np.full(len(w)-1, float(st[\"theta\"][name][0])))"),
    ("        tables.setdefault((arm, seed), []).append((arm, scene, seed))", "        tables.setdefault((arm, scene, seed), []).append((arm, scene, seed))"),
    ("        original = seed in FORMAL_SEEDS", "        original = True"),
    ("    \"temporal\": ((\"stepwise\", \"fine_main\", 2),),", "    \"temporal\": ((\"stepwise\", \"fine_main\", 1),),"),
    ("                   if self.qs and all(pack.ref[(FINE_CF, q)][\"adm\"][t, MEDIUM] for q in self.qs)\n", "                   if self.qs and any(pack.ref[(FINE_CF, q)][\"adm\"][t, MEDIUM] for q in self.qs)\n"),
    ("    return np.searchsorted(np.asarray(edges, np.float64), values, side=\"right\")", "    return np.searchsorted(np.asarray(edges, np.float64), values, side=\"left\")"),
    ("            m = pack.ref[(FINE_CF, q)][\"m\"][:, self.tidx]                       # [W, nT]", "            m = pack.ref[(FINE_CF, q)][\"m\"]"),
    ("            np.add.at(a, (self.pack.inv[sel], self.bins[q][sel, j]), np.asarray(x, np.float64)[sel, t])", "            np.add.at(a, (self.pack.inv[sel], self.bins[q][sel, j]), np.asarray(x, np.float64)[sel, j])"),
    ("            self.strata[\"from_start\"] = {q: np.repeat((fd == 0)[:, None], len(self.Ts), 1) for q in self.qs}", "            self.strata[\"from_start\"] = {q: np.repeat((fd >= 0)[:, None], len(self.Ts), 1) for q in self.qs}"),
    ("        inside = (fd >= 0) & (fd < T)", "        inside = (fd >= 0) & (fd <= T)"),
    ("        complete = {m[1] for m in members} == arm_scenes[arm]", "        complete = True"),
    ("gap[(grid, q)] = float(np.max(np.where(den > 0,", "gap[(grid, q)] = float(np.mean(np.where(den > 0,"),
    ("np.where(num <= ZERO_ATOL, 0., np.inf))))", "np.where(num <= ZERO_ATOL, 0., 0.))))"),
    # —— 两批窗口（预登记 §9）——
    ("                num = np.abs(e-r[\"floor\" if name == \"real\" else \"static\"].mean(0)); den = r[\"static\"].mean(0)-r[\"floor\"].mean(0)",
     "                num = np.abs(e-r[\"floor\" if name == \"real\" else \"static\"].mean(0)); den = r[\"static\"].mean(0)"),
    ("        if not d <= atol:\n            raise ValueError(f\"重合窗口核对：仿真器真值", "        if not d <= 1e-6:\n            raise ValueError(f\"重合窗口核对：仿真器真值"),
    ("                num = abs(float(r[n][:, t].mean()-f[n][rows, t].mean()))", "                num = abs(float(r[n][:, t].mean()-f[n][:, t].mean()))"),
    ("                c[n] = num/den[t] if den[t] > 0 else (0. if num <= ZERO_ATOL else math.inf)", "                c[n] = num/r[\"static\"][:, t].mean() if den[t] > 0 else (0. if num <= ZERO_ATOL else math.inf)"),
    ("        if a is not None and b is not None and not np.array_equal(a, b[rows]):", "        if False:"),
    ("        if not (S-F > 0).all():\n            excluded.append(name); continue", "        if not (S[0]-F[0] > 0):\n            excluded.append(name); continue"),
    ("        if (S[0]-F[0])/S[0] < MIN_RANGE:\n            low.append(name)", "        if (S[0]-F[0])/S[0] < 0:\n            low.append(name)"),
    ("                   and (cells is None or all(cell_name(\"causal\", FINE_CF, T, q) in cells for q in self.qs))]", "                   ]"),
    ("    ref = {k: dict(floor=r[\"floor\"], static=r[\"static\"], m=r[\"m\"], adm=sub.ref[k][\"adm\"].copy()) for k, r in ref.items()}",
     "    ref = {k: dict(floor=r[\"floor\"], static=r[\"static\"], m=r[\"m\"], adm=np.ones_like(sub.ref[k][\"adm\"])) for k, r in ref.items()}"),
    ("        ids_sub = np.isin(full.ids, sub.ids)", "        ids_sub = np.ones(full.n, bool)"),
    ("            if adm.dtype != bool and not (np.isfinite(adm.astype(np.float64)).all() and np.isin(adm, (0, 1)).all()):", "            if False:"),
    ("                if len(w) > 1 and \"theta_ci\" in r:", "                if False:"),
    ("        if scene not in arm_scenes.get(arm, ()):", "        if False:"),
    ("                self.nat_edges[q] = np.quantile(mm.ravel(), [1/3, 2/3])\n                nat[q] = upper_bin(mm, self.nat_edges[q])",
     "                self.nat_edges[q] = np.quantile(mm.ravel(), [1/3, 2/3])\n                nat[q] = np.stack([upper_bin(c, np.quantile(c, [1/3, 2/3])) for c in mm.T], 1)"),
    ("trajectories=[int(v) for v in (cnt[T] > 0).sum(0)])", "trajectories=[int(v) for v in cnt[T].sum(0)])"),
    ("                    sup = ((c >= MIN_WINDOWS) & ((s-f)/s >= MIN_RANGE)).all(axis=0)", "                    sup = ((c >= MIN_WINDOWS) & ((s-f)/s >= MIN_RANGE)).any(axis=0)"),
    ("                    stable = [int(i) for i in np.flatnonzero(sup & ok)]", "                    stable = [int(i) for i in np.flatnonzero(sup)]"),
]
def check():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(REPO/"tests/test_pexam7_inputs.py")], cwd=REPO, capture_output=True)
if check().returncode != 0:
    sys.exit("baseline fails")
src = PR.read_text(encoding="utf-8"); caught = 0
only = {int(x) for x in sys.argv[1:]}          # optional: indices to run (after a change, rerun only the affected mutations)
for i, (a, b) in enumerate(M):
    assert src.count(a) == 1, (i, a)
    if only and i not in only:
        continue
    PR.write_text(src.replace(a, b), encoding="utf-8")
    try:
        hit = check().returncode == 1
    finally:
        PR.write_text(src, encoding="utf-8")
    caught += hit; print(i, "caught" if hit else "MISSED", a[:70].replace("\n", " "), flush=True)
n = len(only) or len(M)
print(f"{caught}/{n} caught"); sys.exit(0 if caught == n else 1)

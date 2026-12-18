"""Deliberate breakages for WALLC2 (persistent disc-pair contact with table friction in physlaw.mechanics). Caught = pytest exit 1
with FAILED lines. Run from po-jepa-full: python tools/wallc2_mutations.py (about 15-25 minutes: the stall mutations run into the
test time limits)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT/"src/po_jepa/physlaw/mechanics.py"
TESTS = ["tests/test_wallc2_disc_contact.py"]
M = [
 ("plastic pair entry without the pressed test", MECH,
  "        return float((v[i]-v[j])@nrm) < V_CONTACT and self._pair_pressed(key, y, n, setup, u, violated)",
  "        return float((v[i]-v[j])@nrm) < V_CONTACT"),
 ("pair pressed sign flipped", MECH, "        return float(np.einsum(\"bd,bd->\", J[0], a))+float(kap[0]) < 0.\n",
  "        return float(np.einsum(\"bd,bd->\", J[0], a))+float(kap[0]) > 0.\n"),
 ("plastic pair threshold far above V_CONTACT", MECH, "        return float((v[i]-v[j])@nrm) < V_CONTACT and",
  "        return float((v[i]-v[j])@nrm) < 100*V_CONTACT and"),
 ("M2 without disc contact", MECH, "    DISC_CONTACT = True         # WALLC2", "    DISC_CONTACT = False        # WALLC2"),
 ("resting bodies keep the pre-solved static friction", MECH, "        a_free[rest] = a_ext[rest]\n", ""),
 ("stick test with mu_k", MECH, "        mu[rest] = mu_s[rest]\n        for b in kinetic:", "        mu[rest] = mu_k[rest]\n        for b in kinetic:"),
 ("soft threshold sign", MECH, "            f = np.where(mu > 0., np.where(s > mu, 1.-mu/s, 0.), 1.)",
  "            f = np.where(mu > 0., np.where(s > mu, 1.+mu/s, 0.), 1.)"),
 ("truth friction of resting bodies not from the solve", MECH,
  "        for b in rest:\n            terms[f\"friction_{b}\"] = m[b]*(a[b]-a_ext[b]-contact[b])\n", ""),
 ("stuck bodies not fixed in the projection", MECH,
  "        if not (active and self.FRICTION):\n            return ()\n        n = self.n_of(setup)",
  "        if True:\n            return ()\n        n = self.n_of(setup)"),
 ("disc contact ticks not recorded", MECH, "            record.setdefault(\"disc_contact_ticks\", []).append(tick_index)\n",
  "            pass\n"),
 ("applicability ignores disc contact", MECH,
  "            or self.wall_in_window(truth, t0, T) or any(t0 <= t < t0+T for t in truth.get(\"disc_contact_ticks\", ()))",
  "            or self.wall_in_window(truth, t0, T)"),
 ("solver drops the wall rows", MECH,
  "        if walls:\n            return np.concatenate((Jp, self._wall_rows(x, walls)[0])), np.concatenate((kap, np.zeros(len(walls))))\n",
  ""),
 ("solver drops the curvature term", MECH, "            return c, s, a, np.einsum(\"cbd,bd->c\", J, a)+kap\n",
  "            return c, s, a, np.einsum(\"cbd,bd->c\", J, a)\n"),
 ("stop map: partners keep their approach to a stuck body", MECH,
  "                    return self._impulses(ys, [], n, setup, violated, fixed, only=(pairs, walls), plastic=set(pairs))[0], speed, \\\n"
  "                        \"stick\"",
  "                    return ys, speed, \\\n                        \"stick\""),
]

# WALLC2 fix1 (Codex review of 397dd53): python tools/wallc2_mutations.py fix1
M_FIX1 = [
 ("M2 contact set without the release filter", MECH,
  "            pairs = tuple(p for p, dd, f in zip(pairs, sep, lam[:len(pairs)]) if dd <= RELEASE_ACC or f > 0.)\n", ""),
 ("M2 contact set drops neutral pairs", MECH, "if dd <= RELEASE_ACC or f > 0.)", "if dd < -RELEASE_ACC or f > 0.)"),
 ("release threshold far too large", MECH, "RELEASE_ACC = 1e-12 ", "RELEASE_ACC = 1e9   "),
 ("stop map over every touching row", MECH, "fixed, only=(pairs, walls), plastic=set(pairs))[0], speed", "fixed, plastic=set(pairs))[0], speed"),
 ("stop map rows from the state after the stop", MECH, "                pairs = self._active(y, n, u, setup, violated)\n                walls = self._walls_of(",
  "                pairs = self._touching(ys, n)[0]\n                walls = self._walls_of("),
 ("closing impulse over every touching row with held bodies", MECH, "(active, walls) if stuck else None,\n", "None,\n"),
 ("no row check after the stick snap", MECH, "            if np.array_equal(a2, a) or (", "            if True or ("),
 ("absolute Armijo round-off allowance", MECH, "            slack = 4e-16*(abs(p0)+float(", "            slack = 4e-16*(1.+abs(p0))+0.*(float("),
 ("no gradient step on the Hessian null space", MECH, "g/(L if L else 1.))", "0.*g)"),
 ("plastic entry through _apply (one event)", MECH,
  "        if self._plastic_entry(key, y, n, setup, u, violated):\n            # fix3",
  "        if False:\n            # fix3"),
 ("certificate margin gate for M2 pairs", MECH, "                    self.CONTACT:\n",
  "                    (self.CONTACT or (self.DISC_CONTACT and g0 <= CERT_MARGIN and rate[key] < V_CONTACT)):\n"),
]

# WALLC2 fix2 (Codex review of fcc87391): python tools/wallc2_mutations.py fix2
M_FIX2 = [
 ("release threshold back at 1e-9", MECH, "RELEASE_ACC = 1e-12 ", "RELEASE_ACC = 1e-9  "),
 ("release threshold zero (round-off drops neutral pairs)", MECH, "RELEASE_ACC = 1e-12 ", "RELEASE_ACC = 0.    "),
 ("release threshold 1e-10", MECH, "RELEASE_ACC = 1e-12 ", "RELEASE_ACC = 1e-10 "),
]

M_FIX3 = [
 ("snap accepted without the complementarity check", MECH,
  "            if np.array_equal(a2, a) or ((w2 >= -tol).all() and", "            if np.array_equal(a2, a) or ((w2 >= -1e300).all() and"),
 ("per-row plastic set ignored", MECH, "            e[elastic] = self.RESTITUTION\n", ""),
 ("plastic entry passes no plastic set", MECH,
  "            return self._impact(y, [key], n, setup, violated, t, events, budget, log,\n"
  "                                plastic=self._plastic_set(y, n, setup, u, violated, (key[1],)))",
  "            return self._impact(y, [key], n, setup, violated, t, events, budget, log,\n                                plastic=None)"),
 ("collision kind ignores the elastic rows", MECH, "approach[c] >= V_CONTACT or elastic[c] else", "approach[c] >= V_CONTACT else"),
 ("scan spy drops the joint-impulse pairs", ROOT/"tools/disc_contact_scan.py",
  "                slow.append({\"speed\": speed, \"pressed\": None, \"pair\": list(pair), \"path\": \"impulses\"})\n",
  "                pass\n"),
]

M_FIX4 = [
 ("snap force rows checked with the old global product bound", MECH, "(w2[lam > 0.] <= tol).all()",
  "float(np.abs(lam*w2).max(initial=0.)) <= tol*float(lam.max(initial=0.))"),
 ("snap force-row bound loosened to RELEASE_ACC*100", MECH, "(w2[lam > 0.] <= tol).all()", "(w2[lam > 0.] <= 1e-10).all()"),
 ("plastic set without the arriving pressed pairs", MECH,
  "            if p not in out and -rate[(\"collision\", p)] < V_CONTACT and", "            if False and"),
 ("plastic set ignores the pressed test", MECH,
  "and self._pair_pressed((\"collision\", p), y, n, setup, u,", "and True or self._pair_pressed((\"collision\", p), y, n, setup, u,"),
 ("closing branch plastic set = contact set only", MECH,
  "None if self.CONTACT else self._plastic_set(y, n, setup, u, violated, active))", "None if self.CONTACT else set(active))"),
 ("_apply plastic entry: contact set only", MECH,
  "                                      plastic=self._plastic_set(y, n, setup, u, violated, (key[1],)))[0]",
  "                                      plastic={key[1], *self._active(y, n, u, setup, violated)})[0]"),
 ("spy dedup back to whole-call masking", ROOT/"tools/disc_contact_scan.py",
  "and not (inside and tuple(pair) == inside[-1]):", "and not inside:"),
]

M_FIX5 = [
 ("snap checks only force rows above tol (fix4)", MECH, "(w2[lam > 0.] <= tol).all()", "(w2[lam > tol] <= tol).all()"),
 ("snap does not check force rows", MECH, "(w2[lam > 0.] <= tol).all()", "True"),
 ("release ignores the contact force (fix4)", MECH, "if dd <= RELEASE_ACC or f > 0.)", "if dd <= RELEASE_ACC)"),
 ("release keeps only forces above 1e-6", MECH, "if dd <= RELEASE_ACC or f > 0.)", "if dd <= RELEASE_ACC or f > 1e-6)"),
 ("release keeps every touching pair", MECH, "if dd <= RELEASE_ACC or f > 0.)", "if True)"),
]


def run():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--noconftest", *TESTS], cwd=ROOT,
                       capture_output=True, text=True, timeout=3600, env={**__import__("os").environ, "PYTHONPATH": str(ROOT/"src")})
    return p.returncode, p.stdout


if __name__ == "__main__":
    rc, out = run()
    assert rc == 0, out[-2000:]
    caught = 0
    muts = {"fix1": M_FIX1, "fix2": M_FIX2, "fix3": M_FIX3, "fix4": M_FIX4, "fix5": M_FIX5}.get(sys.argv[1] if sys.argv[1:] else "", M)
    for name, path, old, new in muts:
        src = path.read_text(encoding="utf-8")
        assert src.count(old) == 1, (name, src.count(old))
        path.write_text(src.replace(old, new), encoding="utf-8")
        try:
            rc, out = run()
        finally:
            path.write_text(src, encoding="utf-8")
        ok = rc == 1 and "FAILED" in out
        caught += ok
        line = next((ln for ln in out.splitlines() if ln.startswith("FAILED")), out.strip().splitlines()[-1] if out.strip() else "")
        print(f"{'caught' if ok else 'MISSED'}: {name} | {line[:160]}", flush=True)
    print(f"{caught}/{len(muts)} caught")

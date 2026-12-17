"""Deliberate breakages for WALLC1 (persistent wall contact in physlaw.mechanics). Caught = pytest exit 1 with FAILED lines.
Run from po-jepa-full: python tools/wallc1_mutations.py (about 15 minutes: the Zeno mutations run into the 120 s test limit)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT/"src/po_jepa/physlaw/mechanics.py"
TESTS = ["tests/test_wallc1_wall_contact.py"]
M = [
 ("plastic without the pressed test", MECH,
  "speed < V_CONTACT and self._pressed_into(key, y, n, setup, u, violated):", "speed < V_CONTACT:"),
 ("pressed sign flipped", MECH, "        return sg*a[i, axis] < 0.\n", "        return sg*a[i, axis] > 0.\n"),
 ("plastic entry books no energy", MECH, "        D = D+.5*self.masses(setup)[i]*v[i, axis]**2\n        v[i, axis] = 0.\n",
  "        v[i, axis] = 0.\n"),
 ("plastic map zeroes the tangential velocity", MECH, "        axis = WALL_AXES[side][0]\n        D = D+", "        axis = 1-WALL_AXES[side][0]\n        D = D+"),
 ("wall clip holds the wrong sign", MECH, "                    if sg*a[i, axis] < 0.:\n                        lam[c] = -m[i]*sg*a[i, axis]; a[i, axis] = 0.",
  "                    if sg*a[i, axis] > 0.:\n                        lam[c] = -m[i]*sg*a[i, axis]; a[i, axis] = 0."),
 ("static test with the full applied force", MECH, "        a_app = self._wall_reduced(a_ext, walls) if walls else a_ext\n",
  "        a_app = a_ext\n"),
 ("friction-stop risk without the wall reduction", MECH,
  "        if walls:\n            ae = np.hypot(*self._wall_reduced(self.external(x, v, u, setup, violated), walls).T)\n", ""),
 ("slip label without the wall reduction", MECH,
  "        if walls:\n            a_ext = self._wall_reduced(a_ext, walls)          # WALLC1: the wall carries the normal part\n", ""),
 ("stop map stick test without the wall reduction", MECH,
  "            if walls:\n                a_ext = self._wall_reduced(a_ext, walls)\n            kind = \"stick\"", "            kind = \"stick\""),
 ("wall contact ticks not recorded", MECH,
  "            record.setdefault(\"wall_contact_ticks\", []).append(tick_index)\n", "            pass\n"),
 ("applicability ignores wall contact ticks", MECH,
  "                or any(t0 <= t < t0+T for t in truth.get(\"wall_contact_ticks\", ())))", ")"),
 ("joint LCP drops the wall rows", MECH, "            J = np.concatenate((Jp, Jw))\n            q = np.concatenate((np.einsum(\"cbd,bd->c\", Jp, a)+(vv-w*w)/d, np.einsum(\"cbd,bd->c\", Jw, a)))",
  "            J = Jp\n            q = np.einsum(\"cbd,bd->c\", Jp, a)+(vv-w*w)/d"),
 ("deriv ignores the wall-aware force law", MECH, "        a, p_act, p_diss, _ = self.accel(x, v, u, setup, violated) if not walls else \\\n            self.accel_walls(x, v, u, setup, violated, walls)",
  "        a, p_act, p_diss, _ = self.accel(x, v, u, setup, violated)"),
 ("plastic threshold far above V_CONTACT", MECH, "            if self.WALL_CONTACT and speed < V_CONTACT and", "            if self.WALL_CONTACT and speed < 100*V_CONTACT and"),
]


def run():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *TESTS], cwd=ROOT,
                       capture_output=True, text=True, timeout=3600)
    return p.returncode, p.stdout


rc, out = run()
assert rc == 0, out[-2000:]
caught = 0
for name, path, old, new in M:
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
print(f"{caught}/{len(M)} caught")

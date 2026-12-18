"""Deliberate breakages for DSET3 M3 (prefix aim, F4 wall contacts). Caught = pytest exit 1 with FAILED lines.
Run from po-jepa-full: python tools/dset3_m3_mutations.py."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
COL = ROOT/"src/po_jepa/physlaw/collisions.py"
TESTS = ["tests/test_dset3_m3_aim_wall.py", "tests/test_dset2_collisions.py"]
M = [
 ("contact after the splice", COL, "hi = t_aim-1.\n", "hi = t_aim+4.\n"),
 ("suffix from stream 1", COL, "core.rng(NAME, trajectory_id, core.STREAM_ACTION_SUFFIX), H)", "core.rng(NAME, trajectory_id+1, core.STREAM_ACTION), H)"),
 ("failure redraws the unaimed value", COL, 'x, v, aims, status = x_un, v_un, [], ("failed" if aim else "unaimed")',
     'x, v, aims, status = (x_un+1., v_un, [], "failed") if aim else (x_un, v_un, [], "unaimed")'),
 ("aim reads a coefficient", COL, '        meta = {**meta, **self.scene_ids_of(geometry, drawn), "earliest_usable_start": geometry["earliest_usable_start"]}\n',
     '        meta = {**meta, **self.scene_ids_of(geometry, drawn), "earliest_usable_start": geometry["earliest_usable_start"]}\n        geometry["x0"] = geometry["x0"]+1e-9*drawn["loss"]*(self.protocol == "v1.3")\n'),
 ("suffix continues from the natural end", COL, 'previous = dataclasses.replace(prefix[-1], end=t_aim, natural_end=t_aim)', 'previous = prefix[-1]'),
 ("straddling segment not cut", COL, 'prefix.append(dataclasses.replace(seg, end=t_aim) if seg.end > t_aim else seg)', 'prefix.append(seg)'),
 ("earliest start = ceil(t_c)", COL, '"earliest_usable_start": t_aim, "protocol": "v1.3"', '"earliest_usable_start": int(math.ceil(max(t_c))), "protocol": "v1.3"'),
 ("penetration not an error", COL, "    if c < -WALL_TOL:\n        raise RuntimeError", "    if c < -1e9:\n        raise RuntimeError"),
 ("dropped return root (old bug)", COL, "        if a < 0.:\n            tau = -2.*v/a\n            return tau if tau <= rem else None\n        return None",
     "        return None"),
 ("far root when closing", COL, "            tau = 2.*c/(s-v)\n", "            tau = (-v+s)/a if a > 0. else 2.*c/(s-v)\n"),
 ("tick-end events left half-resolved", COL, "                rem = 0.\n        raise RuntimeError", "                return y\n        raise RuntimeError"),
 ("unaimed speeds off range", COL, "sp = SPEED[0]+(SPEED[1]-SPEED[0])*cand[:n, 2]", "sp = 1.+(SPEED[1]-SPEED[0])*cand[:n, 2]"),
 ("unaimed reads the actions", COL, "        x_un, v_un = self._unaimed(unaimed_block, radii, n)\n", "        x_un, v_un = self._unaimed(unaimed_block, radii, n)\n        v_un = v_un+np.nan_to_num(plan['u'][0], nan=.5)\n"),
 ("overlapping approaching pair ignored", COL, "    if C <= 0.:\n        return 0.\n", "    if C <= 0.:\n        return None\n"),
 ("failure labelled aimed", COL, '("failed" if aim else "unaimed")', '("aimed" if aim else "unaimed")'),
]
def run():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *TESTS], cwd=ROOT, capture_output=True, text=True, timeout=1800)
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
    if rc not in (0, 1):
        print("ABORT", name, rc, out[-1500:]); sys.exit(2)
    caught += ok
    first = next((l for l in out.splitlines() if l.startswith("FAILED")), "")
    print(("CAUGHT " if ok else "MISSED ")+name, "|", first[:150], flush=True)
print(f"{caught}/{len(M)} caught")
sys.exit(0 if caught == len(M) else 1)

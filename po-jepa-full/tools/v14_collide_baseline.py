"""Same-environment baseline check for V14-collide-table (Codex P2-2): the v1.2 / v1.3 outputs this segment must not move
(bouncing-ball v1.3 schedules, M3 protocol v1.3 aimed and unaimed geometry, actions and initial states, M3 v1.2 geometry,
BouncingBalls() initial states) are hashed twice in the same Python environment: once with the base commit's sources
(git archive of po-jepa-full/src at BASE into a temporary directory) and once with the working tree. Fixed golden hashes
are not used because they differ between machines (numpy / BLAS builds), also for the old sources.

Usage (from po-jepa-full/): python tools/v14_collide_baseline.py [BASE]   -> prints both digests, exit 1 if they differ.
"""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

BASE = "808848e"            # V14-core head this segment started from (before any V14-collide-table change)
HERE = Path(__file__).resolve().parents[1]


def digest() -> dict:
    """Hashes of the v1.2 / v1.3 outputs, computed with whichever po_jepa is importable."""
    import numpy as np
    from po_jepa import second_order as SO
    from po_jepa.physlaw import collisions as C, schedule as S

    def g(*e):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(e))))
    out = {}
    h = hashlib.sha256()
    for i in range(300):
        sc = S.generate("bouncing_balls", g(41, i)); h.update(np.ascontiguousarray(sc.u).tobytes()); h.update(sc.cls.encode())
    out["bb_schedule_v13"] = h.hexdigest()
    M = C.UnequalCollisions(protocol="v1.3"); h = hashlib.sha256()
    for tid in range(3000, 3040):
        st = M.setup(tid); h.update(st.geometry["x0"].tobytes()); h.update(st.geometry["v0"].tobytes())
        h.update(M.actions(tid).tobytes()); h.update(np.asarray(M.initial(st)).tobytes())
        h.update(repr(sorted(st.params.items())).encode())
    for tid in range(3000, 3010):
        st = M.setup(tid, aim=False); h.update(st.geometry["x0"].tobytes()); h.update(st.geometry["v0"].tobytes())
    out["m3_v13"] = h.hexdigest()
    h = hashlib.sha256()
    for tid in range(3000, 3010):
        st = C.MODEL.setup(tid); h.update(st.geometry["x0"].tobytes()); h.update(st.geometry["v0"].tobytes())
        h.update(C.MODEL.actions(tid).tobytes())
    out["m3_v12"] = h.hexdigest()
    B = SO.BouncingBalls(); h = hashlib.sha256()
    for tid in range(50):
        p = {"n": 3}
        h.update(np.asarray(B.initial(tid, p)).tobytes())
        h.update(B.trajectory(tid, g(43, tid).uniform(-.5, .5, (32, 2)), {"n": 3, "restitution": .8, "drag": .2,
                                                                          "drive": 1.}).tobytes())
    out["bb_v13"] = h.hexdigest()
    return out


def digest_at(src: Path) -> dict:
    """digest() in a fresh interpreter whose po_jepa comes from src (same Python, same numpy)."""
    code = (f"import json, sys; sys.path.insert(0, {str(src)!r}); sys.path.insert(1, {str(Path(__file__).parent)!r}); "
            "import v14_collide_baseline as V; print(json.dumps(V.digest()))")
    env = {**os.environ, "PYTHONPATH": "", "OMP_NUM_THREADS": "1"}
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env,
                       cwd=tempfile.gettempdir())
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def base_src(base: str, tmp: Path) -> Path:
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                         check=True).stdout.strip()          # git prints UTF-8; the locale may be cp1252 (Codex fix1 P2)
    rel = HERE.relative_to(Path(top).resolve()).as_posix()
    arc = tmp/"base.tar"
    subprocess.run(["git", "archive", "-o", str(arc), base, f"{rel}/src"], cwd=top, check=True, capture_output=True)
    with tarfile.open(arc) as t:
        t.extractall(tmp, filter="data")
    return tmp/rel/"src"


def compare(base: str = BASE) -> tuple:
    with tempfile.TemporaryDirectory() as d:
        old = digest_at(base_src(base, Path(d)))
    new = digest_at(HERE/"src")
    return old, new


if __name__ == "__main__":
    old, new = compare(sys.argv[1] if len(sys.argv) > 1 else BASE)
    for k in old:
        print(k, old[k][:16], new[k][:16], "same" if old[k] == new[k] else "DIFFERENT")
    sys.exit(0 if old == new else 1)

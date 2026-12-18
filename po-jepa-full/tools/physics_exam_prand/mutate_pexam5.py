"""Deliberate-break check for PEXAM5 (spec §13.1, 13 mutations of the per-trajectory parameter wiring): each must make
tests/test_pexam5_prand.py fail. Run it from a separate checkout (it edits the source in place and restores it)."""
import subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
PE = REPO / "src/po_jepa/physics_exam.py"; PC = REPO / "src/po_jepa/physics_exam_classical.py"
M = [
    (PE, 'a1 = np.array([a10*l.m("a1") for l in laws])', 'a1 = np.array([l.m("a1") for l in laws])'),
    (PE, 'ky = np.array([ky0*l.m("ky") for l in laws])', 'ky = np.array([l.m("ky") for l in laws])'),
    (PE, 'else drive0*l.m("G") for l in laws])', 'else l.m("G") for l in laws])'),
    (PE, 'second_order.SYSTEMS["wave"].source_speed(params)*law.m("G")', 'second_order.Wave.SPEED*law.m("G")'),
    (PE, '    variants.require_dataset_params(v, f"physics_exam {system}：先用 window_variant 按轨迹取参数")\n', ''),
    (PE, '    return variants.resolve(system, v, trajectory_id)', '    return v'),
    (PC, 'g = 0. if law.kind == "action_blind" else v.param(name, "drive")*law.m("G")', 'g = 0. if law.kind == "action_blind" else law.m("G")'),
    (PC, 'new_systems.Push.speed(self, params)*law.m("G")', 'new_systems.Push.SPEED*law.m("G")'),
    (PC, 'k0 = S.coeffs(imp, params)[2]', 'k0 = S.K'),
    (PC, 'k0 = S.gain(imp, params)', 'k0 = S.K'),
    (PC, 'imp.G = g0*law.m("gravity")', 'imp.G = S.G*law.m("gravity")'),
    (PC, 'imp.POLE_DAMPING = c0*law.m("pole_damping")', 'imp.POLE_DAMPING = S.POLE_DAMPING*law.m("pole_damping")'),
    (PC, 'K = second_order.SYSTEMS[name].gain(pe.trajectory_params(name, v))', 'K = second_order.BouncingBalls.K'),
]


def check():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(REPO/"tests/test_pexam5_prand.py")],
                          cwd=REPO, capture_output=True).returncode


if check() != 0:
    sys.exit("baseline fails")
caught = 0
for i, (f, a, b) in enumerate(M):
    src = f.read_text(); assert src.count(a) == 1, (i, a)
    f.write_text(src.replace(a, b))
    try:
        hit = check() == 1
    finally:
        f.write_text(src)
    caught += hit; print(i, "caught" if hit else "MISSED", a[:70], flush=True)
print(f"{caught}/{len(M)} caught")
sys.exit(0 if caught == len(M) else 1)

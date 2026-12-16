"""故意改坏（协作约定 §4）：每处单独改 po_jepa/physics_exam_classical.py，跑 tests/test_pexam_classical.py，应当失败。
usage: python mutate_pexam2.py /path/to/po-jepa-full"""
import subprocess, sys
from pathlib import Path
root = Path(sys.argv[1]); f = root / "src/po_jepa/physics_exam_classical.py"; src = f.read_text()
M = [
    ("VdP 回复力符号", "mu*(1-x*x)*w-k*x+g*u[1]", "mu*(1-x*x)*w+k*x+g*u[1]"),
    ("多粒子作用宽度", "w = np.exp(-(d**2).sum(-1)/(2*s**2))", "w = np.exp(-(d**2).sum(-1)/(s**2))"),
    ("多粒子去相互作用失效", 'a = 0. if law.kind == "no_interaction"', 'a = 0. if law.kind == "no_interactionX"'),
    ("push 摩擦力矩比不乘大小", "rho = self.RHO*size", "rho = self.RHO"),
    ("push 去接触失效", "        if self.CONTACT:\n", "        if True:\n"),
    ("二阶动作系数不扰动", 'imp.K = 0. if law.kind == "action_blind" else type(imp).K*law.m("G")', 'imp.K = 0. if law.kind == "action_blind" else type(imp).K'),
    ("小车摆解耦重力符号", "imp.G/l*math.sin(th)-imp.POLE_DAMPING*om", "-imp.G/l*math.sin(th)-imp.POLE_DAMPING*om"),
    ("RK4 权重", "q = q+h*(k1+2*k2+2*k3+k4)/6\n    return q", "q = q+h*(k1+2*k2+k3+2*k4)/6\n    return q"),
    ("线性化雅可比符号", "return lambda z, u: f0+J@(z-z0)+", "return lambda z, u: f0-J@(z-z0)+"),
    ("二阶只有动作力时位置不随速度变", "out[p] = z[w]; out[w] = d[w]", "out[p] = 0.; out[w] = d[w]"),
    ("弹球动作位移少 1/2", "pos[t, 0]+vel[t, 0]*PERIOD+.5*a*PERIOD**2", "pos[t, 0]+vel[t, 0]*PERIOD+a*PERIOD**2"),
    ("单摆起点角", "th = math.atan2(x, -y)", "th = math.atan2(x, y)"),
    ("小车摆起点角速度符号", "om = ((vxb-vx)*math.cos(th)-vyb*math.sin(th))/l", "om = ((vxb-vx)*math.cos(th)+vyb*math.sin(th))/l"),
    ("弹簧链去耦合回复力", "acc = -2*k*pos-gamma*vel", "acc = -k*pos-gamma*vel"),
    ("弹球去碰撞只去了一半", "        return super()._sgaps(pos)[:4*len(pos)]", "        return super()._sgaps(pos)"),
    ("小车摆参数串位", 'b=val("friction")*law.m("friction")', 'b=val("friction")*law.m("length")'),
]
caught = 0
try:
    for name, a, b in M:
        assert src.count(a) == 1, name
        f.write_text(src.replace(a, b))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_pexam_classical.py"], cwd=root, capture_output=True, text=True)
        ok = r.returncode != 0; caught += ok
        print(f"{'caught' if ok else 'MISSED'}  {name}", flush=True)
finally:
    f.write_text(src)
print(f"{caught}/{len(M)} caught")

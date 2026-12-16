"""故意改坏（协作约定 §4，排查 12-16 的 E7、D5 两段、规格 §11 的随机方向定律、Q-cf 动作和 Codex PEXAM2-2 #3 的多起点打靶）：每处单独改 po_jepa/physics_exam_classical.py，跑
tests/test_pexam_classical.py 里的 audit 测试，应当失败。usage: python mutate_audit.py /path/to/po-jepa-full [名字关键词,…]"""
import subprocess, sys
from pathlib import Path
root = Path(sys.argv[1]); f = root / "src/po_jepa/physics_exam_classical.py"; src = f.read_text()
M = [
    ("差商除以 2Δt", "return (y[1:]-y[:-1])/PERIOD", "return (y[1:]-y[:-1])/(2*PERIOD)"),
    ("差商不用 tick −1", "np.concatenate((np.asarray(prev)[None], np.asarray(states)))", "np.concatenate((np.asarray(states)[:1], np.asarray(states)))"),
    ("打靶前一刻位置符号", "prev_pos = pos-PERIOD*vbar", "prev_pos = pos+PERIOD*vbar"),
    ("打靶残差对错时刻", "r = np.concatenate((target(q)-prev_pos, target(q1)-pos))", "r = np.concatenate((target(q)-prev_pos, target(q1)-prev_pos))"),
    ("打靶只约束一端", "r = np.concatenate((target(q)-prev_pos, target(q1)-pos))", "r = np.concatenate((target(q)-prev_pos, 0*target(q1)))"),
    ("打靶不用执行动作", "q1 = tick(np.asarray(q, dtype=np.float64), u1[0])", "q1 = tick(np.asarray(q, dtype=np.float64), 0*u1[0])"),
    ("返回差商当瞬时速度的旧起点", "    return q1, bad, False, bool(ambiguous)", "    return q_naive, bad, False, bool(ambiguous)"),
    # Codex PEXAM2-2 #3：多起点打靶、多解标记
    ("多解不标记", "ambiguous = any(gap(x[1], q1) > SHOOT_DIFF for x in tied)", "ambiguous = False"),
    ("只用主起点", "for _ in range(SHOOT_STARTS-1)]", "for _ in range(0)]"),
    ("平局不优先主起点", "pick = next((x for x in tied if x[2]), tied[0])", "pick = tied[-1]"),
    ("返回 t−1 而不是 t 的状态", "        q1 = tick(sol.x, u1[0])\n", "        q1 = sol.x\n"),
    ("小车不截回轨道", "b = second_order.CartPole.BOUND; q[0] = np.clip(q[0], -b, b)", "b = second_order.CartPole.BOUND"),
    ("D5 验证段不算见过", 'spec.split_for(t) in ("train", "validation")', 'spec.split_for(t) in ("train",)'),
    ("D5 系统判断反了", "        if spec.system != system:\n", "        if spec.system == system:\n"),
    ("D5 考卷取验证段", 'return list(datasets.parse(SCENES[name]).split_range("test"))', 'return list(datasets.parse(SCENES[name]).split_range("validation"))'),
    ("D5 单摆回到 500 条切分", '"pendulum": "pendulum~tubelet=pair:2000"', '"pendulum": "pendulum~tubelet=pair:500"'),
    ("D5 不跳过超出条数的编号", "if t < spec.count and spec.split_for(t)", "if spec.split_for(t)"),
    # 规格 §11（12-16 更正）：随机方向定律、Q-cf 的 donor 动作
    ("§11 方向种子", "default_rng(DIRECTION_SEED)", "default_rng(DIRECTION_SEED+1)"),
    ("§11 方向不归一", "return g/np.linalg.norm(g, axis=1, keepdims=True)", "return g"),
    ("§11 方向乘子不乘 p", "tuple((n, 1.+p*float(u[k]))", "tuple((n, 1.+float(u[k]))"),
    ("§11 方向乘子符号", "tuple((n, 1.+p*float(u[k]))", "tuple((n, 1.-p*float(u[k]))"),
    ("§11 方向只用 15 个", "for p in doses for j in range(DIRECTIONS)]", "for p in doses for j in range(DIRECTIONS-1)]"),
    ("§11 方向定律漏掉一个参数", "for k, n in enumerate(LAW_PARAMS[system]))", "for k, n in enumerate(LAW_PARAMS[system][:-1]))"),
    ("§11 Q-cf 用自己的动作", "systems.commanded_controls(donor), start, ticks)", "systems.commanded_controls(tid), start, ticks)"),
    ("§11 Q-cf 窗口少一 tick", "systems.commanded_controls(donor), start, ticks)", "systems.commanded_controls(donor), start, ticks-1)"),
]
if len(sys.argv) > 2:                     # 只跑名字里含这些词的（逗号分隔），针对一次修改用
    M = [m for m in M if any(k in m[0] for k in sys.argv[2].split(","))]
caught = 0
try:
    for name, a, b in M:
        assert src.count(a) == 1, name
        f.write_text(src.replace(a, b))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-k", "audit or spec11", "tests/test_pexam_classical.py"], cwd=root,
                           capture_output=True, text=True)
        ok = r.returncode != 0; caught += ok
        print(f"{'caught' if ok else 'MISSED'}  {name}", flush=True)
finally:
    f.write_text(src)
print(f"{caught}/{len(M)} caught")

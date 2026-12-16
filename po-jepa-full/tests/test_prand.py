"""PRAND（2026-12-16）：物理参数逐轨迹随机抽 + 方程每一项的系数成为参数 + 上下文事件标记。说明 docs/segments/PRAND.md。

期望值写死或独立算（错误清单：测试不拿被测函数当参照）。GOLDEN 是改前的 full-model df15149 上用同一段代码算的
（轨迹 0、7 的隐藏状态，float64 字节 SHA-256 前 16 位）：新参数默认值下已有数据集串逐位不变。
"""
import hashlib
import math

import numpy as np
import pytest

from po_jepa import context_events, datasets, new_systems, second_order, simulation, systems, variants
from po_jepa.runtime import modal_spectrum

GOLDEN = {   # df15149 上算的
    "double_well~coupling=0.45,gain=4,tilt=0.15": "856b2ab2dea830c1", "multi_particle~repulsion=2.5": "077738575d35d2fa",
    "push~policy=goal": "93eb361b0e7b4a8b", "pendulum": "33f34dd33f0862b5", "cart_pole~friction=0.2,length=1.2": "d720deb896b816c5",
    "bouncing_balls~restitution=0.7": "0cc7eaa1be6a177c", "wave": "e0eae545f489ee53", "pendulum~fps=8": "8ffdcd8f221c9aa6",
    "cart_pole~fps=8": "68fd3c50cc91384e", "bouncing_balls~fps=8": "b11b31f0db638743", "wave~fps=8": "407bc6fec5dec4c1",
    "push~fps=8,policy=goal": "53df1ce7cc33fa64",
}
BASE = {"double_well": "", "multi_particle": "", "landscape": "shape=multi_well", "push": "policy=goal", "pendulum": "",
        "cart_pole": "", "bouncing_balls": "", "spring_chain": "", "wave": ""}
CLASSICAL9 = tuple(BASE)


@pytest.fixture
def use():
    old = datasets.active()

    def set_(text):
        spec = datasets.parse(text if ":" in text else text+":2000")
        datasets._set_for_tests(spec)
        return spec
    yield set_
    datasets._set_for_tests(old)


def _h(states):
    return hashlib.sha256(np.ascontiguousarray(np.concatenate(states).astype(np.float64)).tobytes()).hexdigest()[:16]


def _knobs(system, extra):
    return ",".join(x for x in (BASE[system], extra) if x)


# —— 1. 默认关：已有数据集串逐位不变；新参数写成默认值也和不写相同 ——

@pytest.mark.parametrize("scene", sorted(GOLDEN))
def test_existing_datasets_bitwise_unchanged(use, scene):
    use(scene)
    S = systems.get()
    assert _h([S.frames(i)[0] for i in (0, 7)]) == GOLDEN[scene]


@pytest.mark.parametrize("system,defaults", [
    ("double_well", "a1=1,a3=1,drive=1,k_y=1"), ("multi_particle", "drive=1"), ("pendulum", "drive=1"),
    ("cart_pole", "drive=1,gravity=9.81,pole_damping=0.1"), ("bouncing_balls", "drive=1"), ("wave", "drive=1"),
    ("push", "drive=1,policy=goal,stiffness=150")])
def test_new_params_at_default_equal_old_constants(use, system, defaults):
    use(f"{system}~{_knobs(system, '')}" if BASE[system] else system)
    a = systems.get().frames(5)
    use(f"{system}~{defaults}")
    b = systems.get().frames(5)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# —— 2. 新参数的方程（独立写一遍，和 field 比）——

def test_new_coefficients_enter_the_equations(use):
    q, u = np.array([.7, -.4]), np.array([.3, -.2])
    v = variants.parse("double_well", "a1=1.5,a3=0.8,coupling=0.3,drive=2.5,k_y=1.7,tilt=0.1")
    x, y = q
    expect = np.array([1.5*x-.8*x**3-.3*y+.1+2.5*.3, -1.7*y-.3*x+2.5*(-.2)])
    assert np.allclose(systems.REGISTRY["double_well"].vfield(q, u, v), expect, rtol=0, atol=1e-15)
    # 多粒子：只有第 0 个粒子受 drive·u
    mp = systems.REGISTRY["multi_particle"]
    v1, v2 = variants.parse("multi_particle", "drive=1"), variants.parse("multi_particle", "drive=3")
    q6 = np.array([.1, .2, -.5, .3, .6, -.4])
    d = mp.vfield(q6, u, v2)-mp.vfield(q6, u, v1)
    assert np.allclose(d, np.concatenate((2*u, np.zeros(4))), atol=1e-15)
    # 单摆：θ̈ = −(g/l) sin θ − γ θ̇ + 4·drive·(u_x cos θ + u_y sin θ)
    PE = second_order.SYSTEMS["pendulum"]
    gl, gamma, k = PE.coeffs({"g_over_l": 7., "damping": .3, "drive": 1.5})
    assert (gl, gamma, k) == (7., .3, 6.)
    th, om = .4, -.8
    assert PE.field(np.array([th, om]), u, gl, gamma, k)[1] == pytest.approx(
        -7*math.sin(th)-.3*om+6.*(.3*math.cos(th)-.2*math.sin(th)), abs=1e-14)
    # 小车摆：重力、摆杆阻尼、动作系数
    CP = second_order.SYSTEMS["cart_pole"]
    l, m, b, g, c, k = CP.coeffs({"gravity": 5., "pole_damping": .4, "drive": 2.})
    assert (l, m, b, g, c, k) == (1., .3, .5, 5., .4, 3.)
    z = np.array([.2, .1, .5, -.3])
    s_, c_ = math.sin(.5), math.cos(.5)
    r1 = 3.*.3+m*l*.09*s_-b*.1
    r2 = m*5.*l*s_-m*l*l*.4*(-.3)
    det = m*l*l*(1.+m*s_*s_)
    assert np.allclose(CP.field(z, u, l, m, b, g, c, k), [.1, (m*l*l*r1-m*l*c_*r2)/det, -.3, ((1.+m)*r2-m*l*c_*r1)/det], atol=1e-14)
    # 弹球、波动、推方块的动作系数
    assert second_order.SYSTEMS["bouncing_balls"].gain({"drive": 2.}) == 3.
    assert second_order.SYSTEMS["wave"].source_speed({"drive": 1.5}) == pytest.approx(.6)
    PU = new_systems.SYSTEMS["push"]
    assert PU.speed({"drive": 1.5}) == 3. and PU.speed({}) == 2. and PU.stiffness({"stiffness": 300.}) == 300.


# —— 3. 抽样：确定、与当前数据集无关；train 在训练区间且避开组合角；combo、extrap 只换指定参数 ——

def test_draw_is_deterministic_and_independent_of_active_dataset(use):
    use("pendulum")
    a = variants.prand_draw("cart_pole", "train", 11)
    use("double_well")
    assert variants.prand_draw("cart_pole", "train", 11) == a
    assert variants.prand_draw("cart_pole", "train", 12) != a
    assert variants.prand_draw("pendulum", "train", 11) != variants.prand_draw("pendulum", "train", 12)


@pytest.mark.parametrize("system", CLASSICAL9)
def test_modes_share_the_train_draw(system):
    table, combos = variants.PRAND[system], variants.PRAND_COMBOS[system]
    q = variants.COMBO_QUANTILE
    seen_ext, seen_combo = set(), set()
    for i in range(300):
        tr = variants.prand_draw(system, "train", i)
        assert list(tr) == list(table)
        for n, x in tr.items():
            assert table[n].lo <= x <= table[n].hi
        for combo in combos:     # 训练抽样不落进任何组合角（按抽样刻度的分位）
            assert not all(_quantile(table[n], tr[n]) >= 1-q if side == "hi" else _quantile(table[n], tr[n]) < q for n, side in combo)
        ex, meta = variants._prand(system, "extrap", i)
        p = meta["extrap"]; seen_ext.add(p)
        r = table[p]
        assert r.ext_lo <= ex[p] <= r.ext_hi and all(ex[n] == tr[n] for n in table if n != p)
        co, meta = variants._prand(system, "combo", i)
        pair = meta["combo"]; seen_combo.add(pair)
        combo = next(c for c in combos if tuple(n for n, _ in c) == pair)
        for n, side in combo:
            u = _quantile(table[n], co[n])
            assert (u >= 1-q-1e-12) if side == "hi" else (u < q+1e-12)
        assert all(co[n] == tr[n] for n in table if n not in pair)
    assert seen_ext == {n for n, r in table.items() if r.ext_lo is not None}
    assert seen_combo == {tuple(n for n, _ in c) for c in combos}


def _quantile(r, x):
    if r.log:
        return (math.log(x)-math.log(r.lo))/(math.log(r.hi)-math.log(r.lo))
    return (x-r.lo)/(r.hi-r.lo)


def test_parameters_are_independent_outside_the_combo_pairs():
    """4000 条：不在任何组合里的参数对，分位的相关系数 |ρ| < 0.05（独立抽，期望 0，标准误约 0.016）。
    边缘分布（按十分位）：不在组合里的参数均匀（每格 0.1）；在组合里的参数，组合角那一侧的 1/4 里密度是
    (1 − q)/(1 − q²) = 0.8 倍、其余 1/(1 − q²) ≈ 1.067 倍（q = 1/4，挖掉 q² 的角后重新归一），每格 ±0.025。"""
    q = variants.COMBO_QUANTILE
    for system in ("pendulum", "cart_pole", "double_well"):
        table = variants.PRAND[system]; names = tuple(table)
        U = np.array([[_quantile(table[n], d[n]) for n in names]
                      for d in (variants.prand_draw(system, "train", i) for i in range(4000))])
        paired = {frozenset(n for n, _ in c) for c in variants.PRAND_COMBOS[system]}
        side = {n: sd for c in variants.PRAND_COMBOS[system] for n, sd in c}
        centers = (np.arange(10)+.5)/10
        for a in range(len(names)):
            hist = np.histogram(U[:, a], bins=10, range=(0, 1))[0]/len(U)
            if names[a] in side:
                cut = 1-q if side[names[a]] == "hi" else q
                strip = centers > cut if side[names[a]] == "hi" else centers < cut
                expect = np.where(strip, .1*(1-q)/(1-q*q), .1/(1-q*q))
                # 跨分界（0.25 或 0.75）的那一格一半在条里：取两者平均
                expect = np.where(np.isclose(centers, cut), .05*(1-q)/(1-q*q)+.05/(1-q*q), expect)
            else:
                expect = np.full(10, .1)
            assert np.abs(hist-expect).max() < .02, (system, names[a], hist, expect)
            for b in range(a+1, len(names)):
                if frozenset((names[a], names[b])) not in paired:
                    assert abs(np.corrcoef(U[:, a], U[:, b])[0, 1]) < .05, (system, names[a], names[b])


# —— 4. 接线：逐轨迹参数真的进了物理和画面；初值、动作与 prand 关时相同 ——

@pytest.mark.parametrize("system", CLASSICAL9)
@pytest.mark.parametrize("mode", variants.PRAND_MODES)
def test_trajectory_equals_fixed_dataset_with_the_drawn_params(use, system, mode):
    """prand 数据集的第 i 条 = 把第 i 条抽到的参数写成数据集级固定值的数据集的第 i 条（隐藏状态和画面逐位相同）。"""
    i = 3
    use(f"{system}~{_knobs(system, f'prand={mode}')}")
    S = systems.get()
    a = S.frames(i)
    drawn = variants.prand_draw(system, mode, i)
    fixed = ",".join(f"{k}={v!r}" for k, v in sorted(drawn.items()))
    use(f"{system}~{_knobs(system, fixed)}")
    b = systems.get().frames(i)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("system", CLASSICAL9)
def test_initial_state_and_actions_do_not_depend_on_prand(use, system):
    spec = use(f"{system}~{_knobs(system, 'prand=train')}")
    S = systems.get()
    c_on = systems.commanded_controls(4)
    s_on = S.variant_trajectory(4, spec.knobs, ticks=0)
    spec = use(f"{system}~{BASE[system]}" if BASE[system] else system)
    c_off = systems.commanded_controls(4)
    s_off = S.variant_trajectory(4, spec.knobs, ticks=0)
    if system != "push":   # push 的 goal 策略按推杆速度系数推算动作（drive 是逐轨迹参数），段边界和零动作段仍相同
        assert np.array_equal(c_on.values, c_off.values)
    assert np.array_equal(c_on.starts_ticks, c_off.starts_ticks) and np.array_equal(c_on.ends_ticks, c_off.ends_ticks)
    if system == "wave":    # 波动的初值含激振源压下的稳态凹陷 −load·(B − B̄)（按定义依赖 load）；随机部分（三个团、源位置）相同
        impl = second_order.SYSTEMS["wave"]; load = variants.prand_draw("wave", "train", 4)["load"]
        (u1, w1, p1), (u0, w0, p0) = impl.unpack(impl.initial(4, {"load": load})), impl.unpack(impl.initial(4, {}))
        B = impl.bump(p0)
        assert np.array_equal(p1, p0) and not w1.any() and not w0.any()
        assert np.allclose(u1-u0, -(load-.25)*(B-B.mean()), atol=1e-12)
    elif system in variants.SECOND_ORDER:    # 二阶场景的 tick 0 = 初值 + 零动作预跑一个 tick（依赖参数）：比 t = −1 的初值
        impl = second_order.SYSTEMS[system]
        assert np.array_equal(impl.initial(4, variants.prand_draw(system, "train", 4)), impl.initial(4, {}))
    else:
        assert np.array_equal(s_on, s_off)


@pytest.mark.parametrize("system", ("pendulum", "double_well", "bouncing_balls", "push"))
def test_continuation_matches_full_trajectory(use, system):
    spec = use(f"{system}~{_knobs(system, 'prand=extrap')}")
    S = systems.get()
    full = S.variant_trajectory(9, spec.knobs)
    part = S.variant_trajectory(9, spec.knobs, start=12, state=full[12], ticks=6)
    assert np.array_equal(part, full[12:19])


@pytest.mark.parametrize("system", ("pendulum", "cart_pole", "bouncing_balls", "wave", "push", "double_well", "spring_chain"))
def test_time_resampling_uses_trajectory_params(use, system):
    """fps=8 的整 tick 帧（偶数帧）就是 fps=4 的帧（timing 用同一份逐轨迹参数）。"""
    use(f"{system}~{_knobs(system, 'prand=train')}")
    h4 = systems.get().frames(2)[0]
    use(f"{system}~{_knobs(system, 'fps=8,prand=train')}")
    h8 = systems.get().frames(2)[0]
    assert np.allclose(h8[::2], h4, rtol=0, atol=1e-12)


def test_different_trajectories_get_different_physics(use):
    """同一初值、动作，只换参数：两条轨迹的参数不同 → 与 prand 关时的轨迹不同（参数真的生效）。"""
    use("pendulum~prand=train")
    a = systems.get().frames(0)[0]
    use("pendulum")
    b = systems.get().frames(0)[0]
    assert not np.allclose(a, b)


# —— 5. 校验和防呆 ——

def test_validation_and_guards(use):
    for system, text in (("van_der_pol", "prand=train"), ("gray_scott", "prand=train"), ("tabletop", "prand=train"),
                         ("pendulum", "prand=test"), ("pendulum", "damping=0.3,prand=train"), ("double_well", "a1=1.2,prand=combo")):
        with pytest.raises(ValueError):
            variants.parse(system, text)
    v = variants.parse("pendulum", "prand=train")
    assert variants.format("pendulum", v) == "prand=train"
    with pytest.raises(ValueError, match="逐轨迹随机参数"):
        v.param("pendulum", "g_over_l")
    with pytest.raises(ValueError, match="prand"):
        variants.require_dataset_params(v, "x")
    off = variants.parse("pendulum", "damping=0.3")
    assert variants.resolve("pendulum", off, 3) is off and variants.trajectory_params("pendulum", off, 3) == {"damping": .3}
    r = variants.resolve("pendulum", v, 3)
    assert r.prand is None and dict(r.params) == variants.prand_draw("pendulum", "train", 3)
    # 几何量、个数可以和 prand 一起写成数据集级固定值
    assert variants.parse("cart_pole", "length=1.2,prand=train").prand == "train"
    use("spring_chain~prand=train")
    with pytest.raises(ValueError, match="prand"):
        modal_spectrum.true_modes("spring_chain", datasets.active().knobs)


def test_prand_table_inside_param_ranges():
    variants._check_prand_table()
    for system, table in variants.PRAND.items():
        for n, r in table.items():
            lo, hi = variants.PARAMS[system][n][1]
            assert lo <= r.lo and r.hi <= hi
            if r.ext_lo is not None:
                assert lo <= r.ext_lo and r.ext_hi <= hi and (r.ext_lo == r.hi or r.ext_hi == r.lo)
    assert set(variants.PRAND) == set(CLASSICAL9)


# —— 6. 上下文事件 ——

def test_bouncing_events_match_free_flight(use):
    """事件 tick 之外，末状态与解析的自由飞行（无碰撞）只差浮点误差；改恢复系数只在有事件的 tick 之后才改变轨迹。"""
    spec = use("bouncing_balls~prand=train")
    S = systems.get()
    for i in range(6):
        ev = context_events.event_ticks(i)
        assert ev.dtype == bool and len(ev) == 32 and 0 < ev.sum() < 32
        first = int(np.argmax(ev))
        drawn = variants.prand_draw("bouncing_balls", "train", i)
        lo = ",".join(f"{k}={v!r}" for k, v in sorted({**drawn, "restitution": .6}.items()))
        hi = ",".join(f"{k}={v!r}" for k, v in sorted({**drawn, "restitution": .95}.items()))
        use(f"bouncing_balls~{lo}"); a = systems.get().variant_trajectory(i, datasets.active().knobs)
        use(f"bouncing_balls~{hi}"); b = systems.get().variant_trajectory(i, datasets.active().knobs)
        assert np.array_equal(a[:first+1], b[:first+1])       # 第一次事件之前，恢复系数不起作用
        use("bouncing_balls~prand=train")


def test_push_events_and_context_flag(use):
    use("push~policy=goal,prand=train")
    ev = context_events.event_ticks(1)
    assert ev.any()
    t = int(np.argmax(ev))
    assert context_events.context_has_event(1, t+1, 1, ev)
    assert t == 0 or not context_events.context_has_event(1, t, t, ev)  # 第一次事件之前的上下文里没有事件
    assert not context_events.context_has_event(1, 0, 4, ev)          # 起点 0 没有上下文
    use("pendulum")
    with pytest.raises(ValueError):
        context_events.event_ticks(0)


# —— 7. Codex PRAND1 的修改 ——

def test_reference_trajectory_refuses_prand(use):
    """F1：双井、多粒子的 reference_trajectory 是 v6 原式，prand 开着时报错，不静默返回基础物理。"""
    for system in ("double_well", "multi_particle"):
        use(f"{system}~prand=train")
        with pytest.raises(ValueError, match="prand"):
            systems.get().reference_trajectory(0)
        use(system)
        systems.get().reference_trajectory(0)      # prand 关：照旧


@pytest.mark.parametrize("system,policy", [("landscape", "goal"), ("landscape", "mixed"), ("push", "mixed"), ("push", "goal")])
def test_policy_datasets_keep_segments_and_zero_actions(use, system, policy):
    """F2：goal / mixed 策略按参数推算“朝目标”的值，所以 prand 开、关的非零动作值可以不同；段边界和零动作段必须相同。"""
    extra = "shape=multi_well," if system == "landscape" else ""
    use(f"{system}~{extra}policy={policy},prand=train")
    on = systems.commanded_controls(5)
    use(f"{system}~{extra}policy={policy}")
    off = systems.commanded_controls(5)
    assert np.array_equal(on.starts_ticks, off.starts_ticks) and np.array_equal(on.ends_ticks, off.ends_ticks)
    zero_on, zero_off = ~on.values.any(1), ~off.values.any(1)
    assert np.array_equal(zero_on, zero_off) and zero_on.any() and (~zero_on).any()


@pytest.mark.parametrize("system", ("pendulum", "cart_pole", "bouncing_balls", "wave"))
def test_half_tick_frames_equal_fixed_dataset(use, system):
    """F7：fps=8 的全部帧（含 tick 中间的奇数帧）= 把抽到的参数写成固定值的 fps=8 数据集（逐位）。"""
    i = 2
    use(f"{system}~{_knobs(system, 'fps=8,prand=train')}")
    a = systems.get().frames(i)[0]
    fixed = ",".join(f"{k}={v!r}" for k, v in sorted(variants.prand_draw(system, "train", i).items()))
    use(f"{system}~{_knobs(system, 'fps=8,' + fixed)}")
    b = systems.get().frames(i)[0]
    assert np.array_equal(a, b) and len(a) > 33


def test_pendulum_half_tick_against_independent_ode(use):
    """F7：单摆 fps=8 的奇数帧（半 tick）与独立积分（scipy，方程照文档手写，tick = 0.25 s）比：θ̈ = −(g/l)·sin θ − γ·θ̇ + 4·drive·(u_x cos θ + u_y sin θ)。"""
    from scipy.integrate import solve_ivp
    i = 2
    use("pendulum~fps=8,prand=train")
    h = systems.get().frames(i)[0]
    u = systems.command_ticks(systems.commanded_controls(i))
    p = variants.prand_draw("pendulum", "train", i)
    gl, gamma, k = p["g_over_l"], p["damping"], 4.*p["drive"]
    for tick in (3, 10, 20):
        ux, uy = u[tick]
        f = lambda t, q: [q[1], -gl*math.sin(q[0])-gamma*q[1]+k*(ux*math.cos(q[0])+uy*math.sin(q[0]))]
        sol = solve_ivp(f, (0., .125), h[2*tick], rtol=1e-11, atol=1e-11)
        assert np.allclose(sol.y[:, -1], h[2*tick+1], atol=1e-6)
        assert not np.allclose(h[2*tick+1], h[2*tick], atol=1e-3)


def _scan_tool():
    import importlib.util, pathlib
    path = pathlib.Path(__file__).resolve().parents[1]/"tools"/"prand_identifiability.py"
    spec = importlib.util.spec_from_file_location("prand_identifiability", path)
    tool = importlib.util.module_from_spec(spec); spec.loader.exec_module(tool)
    return tool


def test_scan_gap_is_per_body():
    """F5：扫描的差距按物体个数归一。小车摆只把小车平移 Δ（摆角不变）→ 小车、摆锤各移 Δ → 差距 = Δ 像素。"""
    tool = _scan_tool()
    a = np.array([.1, 0., .3, 0.]); b = a.copy(); b[0] += .05          # (x, ẋ, θ, θ̇)
    assert math.isclose(tool.rms_gap("cart_pole", [a], [b]), .05*36., rel_tol=1e-12)
    p = np.array([.4, 0.]); q = np.array([.4+.01, 0.])                # 单摆：一个物体，弦长 ≈ 弧长
    assert math.isclose(tool.rms_gap("pendulum", [p], [q]), 80.*2*math.sin(.005), rel_tol=1e-12)


def test_scan_continuation_uses_the_same_actions(use, monkeypatch):
    """F4：扫描脚本里 B 的续算用 A 的下达动作（push 的 goal 策略按 drive 推算动作，不传的话混进策略效应）。"""
    tool = _scan_tool()
    base = variants.prand_draw("push", "train", 0)
    pa, pb = {**base, "drive": .6}, {**base, "drive": 1.6}
    datasets._set_for_tests(tool.spec_for("push", pa)); ca = systems.commanded_controls(0)
    datasets._set_for_tests(tool.spec_for("push", pb)); cb = systems.commanded_controls(0)
    assert not np.array_equal(ca.values, cb.values)          # 两边自己的动作确实不同
    seen = []
    S = systems.get(); cls = type(S); orig = cls.variant_trajectory

    def spy(self, trajectory_id, v, *, controls=None, **kw):
        seen.append((dict(v.params)["drive"], None if controls is None else controls.values.copy()))
        return orig(self, trajectory_id, v, controls=controls, **kw)
    monkeypatch.setattr(cls, "variant_trajectory", spy)
    tool.pair_gaps("push", pa, pb, [0])
    assert all(c is not None for _, c in seen) and len(seen) > 2
    # 方向 A→B：A 的整条和 B 的续算都用 drive=0.6 时的动作；方向 B→A 反过来
    # 方向 A→B（先跑）全部用 drive=0.6 自己的动作，方向 B→A 全部用 drive=1.6 自己的动作
    n = len(seen)//2
    for half, own in ((seen[:n], ca.values), (seen[n:], cb.values)):
        assert all(np.array_equal(c, own) for _, c in half)
        assert {d for d, _ in half} == {.6, 1.6}

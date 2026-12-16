"""2026-12-05 场景修正：landscape、push、spring_chain 的基础场景让名字里的物理在默认数据里真的发生，小车倒立摆改名小车摆。

任务单 unified-plan/scenes/2026-12-05_scene-fixes-spec.md（项目文件夹）§2 的验收 1–7、10。期望值写死或独立算
（错误清单：测试不拿被测函数当参照）；改前的哈希在 42bde93（改前的 full-model）上用同一段代码算出。
"""
import hashlib

import numpy as np
import pytest

from po_jepa import datasets, protocols, second_order, simulation, systems, variants

LANDSCAPE = "landscape~depth=0.25,drive=2,shape=multi_well"
PUSH = "push~policy=goal"
SPRING = "spring_chain~drive=3"


@pytest.fixture
def use():
    old = datasets.active()

    def set_(system, knobs="", count=2000):
        spec = datasets.DatasetSpec(system, count, variants.format(system, variants.parse(system, knobs)))
        datasets._set_for_tests(spec)
        return spec
    yield set_
    datasets._set_for_tests(old)


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()[:16]


# —— 1. drive 默认 1：已有数据集串的轨迹逐位不变 ——

BEFORE = {   # 42bde93 上算的（轨迹 0、7、1999 的隐藏状态，float64 字节的 SHA-256 前 16 位）
    "landscape~shape=multi_well": "1299676d4547639b", "landscape~shape=ring": "2c218123a4f143c6",
    "landscape~shape=periodic": "7b227de3935d412d", "landscape~shape=obstacles": "eea007c21ad7cb36",
}


@pytest.mark.parametrize("shape", variants.SHAPES)
def test_landscape_default_drive_is_bitwise_unchanged(use, shape):
    use("landscape", f"shape={shape}")
    S = systems.get()
    assert _h(np.stack([S.reference_trajectory(i) for i in (0, 7, 1999)])) == BEFORE[f"landscape~shape={shape}"]


def test_spring_chain_and_goal_policy_default_drive_are_bitwise_unchanged(use):
    use("spring_chain")
    S = systems.get()
    assert _h(np.stack([S.variant_trajectory(i, datasets.active().knobs) for i in (0, 7, 1999)])) == "5fa4a0a37dc16179"
    use("spring_chain", "fps=8")                     # tick 内部时刻走 timing 的矩阵指数（和 matrices 共用生成元）
    assert _h(np.stack([systems.get().frames(i)[0] for i in (0, 7)])) == "3bd10f023115a841"
    use("landscape", "shape=multi_well,policy=goal")   # goal 策略的开环推算 K = drive = 1
    assert _h(systems.commanded_controls(3).values) == "7c6def1544649941"
    use("landscape", "depth=0.25,gain=2,shape=multi_well")
    S = systems.get()
    assert _h(np.stack([S.reference_trajectory(i) for i in (0, 7, 1999)])) == "0e49cc01f85b4f53"


# —— 2. drive = k 与 gain = k 相同（没有执行噪声和饱和时）——

def test_landscape_drive_equals_gain_bitwise(use):
    use("landscape", "depth=0.25,drive=2,shape=multi_well")
    S = systems.get()
    got = np.stack([S.reference_trajectory(i) for i in (0, 7, 1999)])
    assert _h(got) == "0e49cc01f85b4f53"             # 就是上面 depth=0.25,gain=2 的哈希


def test_spring_chain_drive_equals_gain(use):
    for drive_knobs, gain_knobs in (("drive=3", "gain=3"), ("drive=3,fps=8", "fps=8,gain=3")):
        use("spring_chain", drive_knobs)
        a = np.stack([systems.get().frames(i)[0] for i in (0, 7, 1999)])
        use("spring_chain", gain_knobs)
        b = np.stack([systems.get().frames(i)[0] for i in (0, 7, 1999)])
        assert np.abs(a-b).max() <= 1e-12           # 只差矩阵指数的舍入（K·drive 进生成元 vs 动作先乘增益）
    use("spring_chain", "drive=3")
    a = np.stack([systems.get().frames(i)[0] for i in (0, 7, 1999)])
    use("spring_chain")
    c = np.stack([systems.get().frames(i)[0] for i in (0, 7, 1999)])
    assert np.abs(a-c).max() > .01                   # drive 确实起作用


def test_spring_chain_generator_has_drive_in_the_forcing_entry():
    impl = second_order.SYSTEMS["spring_chain"]
    A1, A3 = impl.generator({}), impl.generator({"drive": 3.})
    n = 4
    assert A1[n, 2*n] == 1.5 and A3[n, 2*n] == 4.5
    diff = A3 != A1
    assert diff.sum() == 1 and diff[n, 2*n]          # 只改第 0 个质点加速度里的动作项
    assert impl.modes({"drive": 3.})[0].tolist() == impl.modes({})[0].tolist()


# —— 3. 场景表 ——

def test_scene_lists_are_canonical():
    assert protocols.SCENES[4] == LANDSCAPE and protocols.SCENES[6] == PUSH
    assert protocols.SECOND_ORDER_SCENES[4] == SPRING and protocols.PAIR_SCENES[4] == "spring_chain~drive=3,tubelet=pair"
    assert len(protocols.DEFAULT_SCENES) == 12 and len(protocols.JOB_SCENES) == 17
    for s in protocols.JOB_SCENES:
        system, _, knobs = s.partition("~")
        assert variants.format(system, variants.parse(system, knobs)) == knobs
    assert protocols.split_scenes(",".join(protocols.JOB_SCENES)) == list(protocols.JOB_SCENES)
    with pytest.raises(ValueError):
        protocols.split_scenes("double_well,drive=2")


# —— 4. merged：只有 REBASED 里的能覆盖 ——

def test_merged_override_only_for_rebased():
    assert protocols.REBASED == {("landscape", "depth"), ("push", "policy")}
    assert protocols.merged(LANDSCAPE, "depth=0.5") == "depth=0.5,drive=2,shape=multi_well"
    assert protocols.merged(PUSH, "policy=mixed") == "policy=mixed"
    assert protocols.merged(PUSH, "policy=random") == ""            # 叠回默认 = 不带调节项的 push
    for scene, extra in ((LANDSCAPE, "drive=3"), (LANDSCAPE, "shape=ring"), (SPRING, "drive=1"),
                         ("double_well~gain=4", "gain=2"), ("pendulum~tubelet=pair", "tubelet=dup")):
        with pytest.raises(ValueError, match="不能覆盖"):
            protocols.merged(scene, extra)


# —— 5. 协议格 ——

def test_every_protocol_cell_differs_from_its_base_and_counts_are_unchanged():
    for s in protocols.DEFAULT_SCENES:
        base = s.partition("~")[2]
        for pid, level, t in protocols.tests(s, protocols.LEVELS):
            assert protocols.merged(s, t) != base, (s, pid, level)
    # 改前（42bde93）各场景的适用格数：标准档、三档合计
    assert [len(protocols.tests(s)) for s in protocols.DEFAULT_SCENES] == [13, 13, 13, 9, 13, 9, 12, 11, 11, 9, 11, 11]
    assert [len(protocols.tests(s, protocols.LEVELS)) for s in protocols.DEFAULT_SCENES] == \
        [37, 37, 37, 26, 37, 26, 34, 32, 32, 26, 32, 32]


def test_landscape_and_push_levels_are_rebased():
    depth = lambda pid: [float(protocols.BY_ID[pid].levels["landscape"][lv].removeprefix("depth="))
                         for lv in protocols.LEVELS]
    assert depth("P1") == [.375, .5, .75] and depth("P2") == [.1875, .125, .0625]
    assert min(depth("P1")) > .25 > max(depth("P2"))
    assert [d/.25 for d in depth("P1")] == [1.5, 2., 3.] and [d/.25 for d in depth("P2")] == [.75, .5, .25]   # 倍数不变
    assert protocols.BY_ID["P7"].levels["push"] == {"轻": "policy=mixed", "标准": "policy=random"}
    assert protocols.BY_ID["P7"].levels["landscape"] == {"轻": "policy=mixed", "标准": "policy=goal"}
    assert protocols.BY_ID["P13"].levels["landscape"]["标准"] == "depth=0.5,gain=2,background=checker,color=white"
    assert variants.PARAMS["landscape"] == {"depth": (1., (.05, 3.)), "drive": (1., (.25, 4.))}
    assert variants.PARAMS["spring_chain"]["drive"] == (1., (.25, 6.))     # PRAND（2026-12-16）放宽上限 4 → 6
    # PRAND（2026-12-16）加了 13 个方程系数参数（双井 a1、a3、k_y、drive；多粒子、单摆、弹球、波动的 drive；小车摆 gravity、
    # pole_damping、drive；推方块 stiffness、drive），见 tests/test_prand.py；CTX 加了 double_well.tilt_drift（默认 0）
    assert sum(len(p) for p in variants.PARAMS.values()) == 47


# —— 6. goal 策略按 drive 推算 ——

def test_landscape_goal_policy_uses_drive(use):
    use("landscape", "depth=0.25,drive=2,policy=goal,shape=multi_well")
    v = datasets.active().knobs
    S = systems.get()
    p0, target, k = S.policy_anchor(5, v, simulation._rng(5, 9))
    assert k == 2.
    g9 = simulation._rng(5, 9)
    assert np.array_equal(target, g9.uniform(-1.5, 1.5, 2))
    assert np.array_equal(p0, simulation._rng(5, 0).uniform(-1.8, 1.8, 2))
    # 独立重算第一个非零段（第一段非零时它只用到流 9 的目标数之后的硬币和探索噪声）：
    # 下达动作 = (目标 − 初值)/(drive·1 秒) + 探索噪声，再截断到 ±0.5
    checked = 0
    for tid in range(40):
        use("landscape", "depth=0.25,drive=2,policy=goal,shape=multi_well")
        c = systems.commanded_controls(tid)
        if not c.values[0].any():
            continue
        g9 = simulation._rng(tid, 9); target = g9.uniform(-1.5, 1.5, 2)
        g9.random(); explore = g9.normal(0., systems.POLICY_EXPLORE, 2)
        start = simulation._rng(tid, 0).uniform(-1.8, 1.8, 2)
        want = np.clip((target-start)/(2.*systems.POLICY_HORIZON)+explore, -.5, .5)
        np.testing.assert_allclose(c.values[0], want, rtol=0, atol=1e-15)
        use("landscape", "policy=goal,shape=multi_well")      # drive = 1：同一段的值不同（除非两边都被截断）
        if np.abs(want).max() < .5:
            assert not np.allclose(systems.commanded_controls(tid).values[0], want)
        checked += 1
    assert checked >= 20
    # 乘上 drive 后 1 秒内走到目标（不计势能、探索噪声为 0 时）
    np.testing.assert_allclose(p0+2.*((target-p0)/(2.*systems.POLICY_HORIZON))*systems.POLICY_HORIZON, target)


# —— 7. 名字里的物理（固定编号、小样本，阈值留余量）——

def _crossings(q):
    """每条轨迹 x、y 两个轴的越阱次数（|坐标| > 0.3 才算在某一侧，滞回同 E8）。"""
    side = np.where(q > .3, 1, np.where(q < -.3, -1, 0))
    n = 0
    for ax in range(2):
        s = side[:, ax]; s = s[s != 0]
        n += int((np.diff(s) != 0).sum())
    return n


def test_landscape_default_has_well_crossings(use):
    use("landscape", "depth=0.25,drive=2,shape=multi_well")
    S = systems.get()
    total = sum(_crossings(S.reference_trajectory(i)[:, :2]) for i in range(50))
    assert total >= 1                                # 实测 0.53 次每条
    use("landscape", "shape=multi_well")             # 改前的默认：同一批编号 0 次（任务单 §0）
    S = systems.get()
    assert sum(_crossings(S.reference_trajectory(i)[:, :2]) for i in range(50)) < total


def test_push_goal_moves_the_block(use):
    use("push", "policy=goal")
    S = systems.get()
    tr = np.stack([S.reference_trajectory(i) for i in range(20)])
    db = np.linalg.norm(tr[:, 1:22, 2:4]-tr[:, :21, 2:4], axis=-1)*48.
    assert (db > 1).mean() >= .15                    # 实测 29%（随机策略 3%）


def test_spring_chain_drive3_moves_the_other_masses(use):
    use("spring_chain", "drive=3")
    v = datasets.active().knobs; S = systems.get(); impl = second_order.SYSTEMS["spring_chain"]; params = dict(v.params); n = 4
    eo = []
    for i in range(20):
        st = S.variant_trajectory(i, v)
        U = systems.applied_ticks(i, v, systems.commanded_controls(i))
        for s in range(0, 21, 2):
            end = st[s+4, :2*n].reshape(n, 2)
            z = impl.advance(st[s], np.zeros_like(U), params, s, 4)[-1, :2*n].reshape(n, 2)
            eo.append(np.linalg.norm(end-z, axis=-1)[1:].max()*48.)
    assert (np.array(eo) > 1).mean() >= .6           # 实测 87%（drive=1 时动作对别的质点 ≤ 1.9 像素）


# —— 10. 中文名 ——

def test_cart_pole_is_called_cart_pendulum():
    assert "小车摆" in systems.REGISTRY["cart_pole"].description and "倒立" not in systems.REGISTRY["cart_pole"].description
    assert "下垂" in systems.REGISTRY["cart_pole"].description
    assert second_order.CartPole.__doc__.startswith("小车摆")

"""WMS-c：CEM 规划、回合表、代价、上游环境接入、汇总判定（docs/segments/WMS-c.md）。

上游金标准（CEMPlanner、ReprTargetDistMPCObjective、sample_traj_segment_from_dset、compute_task_distribution）和
真环境（Wall、Push-T）的测试需要 jepa-wms @ 13cf1d9 的 checkout：环境变量 WMS_JEPA_WMS_ROOT 指向它，没有就跳过。
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from po_jepa.losses import LossConfig, jepa_distance
from po_jepa.wms import envs as ev
from po_jepa.wms import planning as pl
from po_jepa.wms import planning_report as pr

UPSTREAM = os.environ.get("WMS_JEPA_WMS_ROOT")
needs_upstream = pytest.mark.skipif(not UPSTREAM or not Path(UPSTREAM, "evals").is_dir(), reason="no jepa-wms checkout")


def _upstream_function(relpath: str, name: str, cls: str | None = None, extra: dict | None = None):
    """从上游文件里取出一个函数（或类方法）的源码单独执行，不导入它所在模块的重依赖。"""
    tree = ast.parse(Path(UPSTREAM, relpath).read_text(encoding="utf-8"))
    body = tree.body
    if cls is not None:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls).body
    fn = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[fn], type_ignores=[])
    log = types.SimpleNamespace(info=lambda *a, **k: None)
    ns = {"torch": torch, "np": np, "log": log, "logger": log, **(extra or {})}
    exec(compile(module, relpath, "exec"), ns)
    return ns[name]


class _Cfg(dict):
    """OmegaConf 式的点访问 + get。"""
    def __getattr__(self, k):
        v = self[k]
        return _Cfg(v) if isinstance(v, dict) else v


# ---------------------------------------------------------------- 回合表

def test_episode_table_matches_upstream_formula():
    table = pl.episode_table()
    assert len(table) == 96 and [e.index for e in table] == list(range(96))
    assert table[0].rank == 0 and table[0].local_seed == 1 and table[0].seed == 1
    e = table[13]
    assert (e.rank, e.local_seed, e.seed) == (1, 6001, 6001*6001 + 13*6001)
    e = table[95]
    assert (e.rank, e.local_seed) == (7, 42001) and e.seed == (42001*42001 + 95*42001) % (2**32 - 2)
    with pytest.raises(ValueError):
        pl.episode_table(97)


@needs_upstream
def test_episode_table_matches_upstream_task_distribution():
    ctd = _upstream_function("evals/simu_env_planning/planning/utils.py", "compute_task_distribution")
    for rank in range(8):
        cfg = _Cfg(distributed={"distribute_multitask_eval": True}, meta={"eval_episodes": 96}, tasks=["x"],
                   world_size=8, rank=rank)
        tasks, eps = ctd(cfg)
        assert tasks == [0]
        assert [e.index for e in pl.episode_table() if e.rank == rank] == eps[0]


@needs_upstream
def test_pusht_draws_match_upstream_sampler():
    sample = _upstream_function("evals/simu_env_planning/planning/plan_evaluator.py", "sample_traj_segment_from_dset",
                                cls="PlanEvaluator")
    rng = np.random.default_rng(3)
    lengths = [int(x) for x in rng.integers(20, 250, size=21)]          # 有几条短于 31，触发重抽

    class Dset:
        def __len__(self): return len(lengths)
        def get_seq_length(self, i): return lengths[i]
        def __getitem__(self, i):
            n = lengths[i]
            return ({"visual": torch.arange(n)}, torch.zeros(n, 2), (1000*i + torch.arange(n, dtype=torch.float32))[:, None],
                    None, {})

    table = pl.episode_table()
    ours = pl.pusht_dset_draws(table, lengths)
    cfg = _Cfg(task_specification={"env": {}, "task": "pusht-base", "goal_H": 6}, frameskip=5)
    for rank in range(8):
        agent = types.SimpleNamespace(dset=Dset(), local_generator=torch.Generator().manual_seed(1 + 6000*rank))
        for e in [e for e in table if e.rank == rank]:
            obs, state, act, info = sample(None, cfg, agent, traj_len=31)
            assert divmod(int(state[0, 0]), 1000) == ours[e.index]
            assert obs["visual"].shape[0] == 31


# ---------------------------------------------------------------- 候选动作 → 控制 → 物理动作

def test_candidate_controls_layout():
    spec = ev.control_spec(ev.get("wall"))
    u = torch.arange(2*6*10, dtype=torch.float32).reshape(2, 6, 10)/100
    c = pl.candidate_controls(u, spec, "cpu", ("a", "b"))
    assert c.u_values.shape == (2, 30, 2) and torch.equal(c.duration, torch.full((2,), 6., dtype=torch.float64))
    assert torch.equal(c.u_values[1, 5*3 + 2], u[1, 3, 4:6])          # 第 3 步第 2 个环境步 = 10 维里的第 4、5 位
    assert torch.allclose(c.starts[0], torch.arange(30, dtype=torch.float64)/5)
    assert torch.allclose(c.ends[0, -1], torch.tensor(6., dtype=torch.float64))


def test_to_physical_and_zero_plan():
    env = ev.get("pusht")
    u = torch.randn(6, 10, generator=torch.Generator().manual_seed(0))
    a = pl.to_physical(u, env)
    assert a.shape == (30, 2) and a.dtype == torch.float32
    assert torch.allclose(a[7], u[1, 4:6]*torch.tensor(env.action_std) + torch.tensor(env.action_mean))
    assert torch.allclose(pl.to_physical(pl.zero_plan(env, 6), env), torch.zeros(30, 2), atol=1e-7)
    # random 行（也是共同动作）的噪声和 CEM 第一轮的噪声不能是同一串
    ep, cfg = pl.episode_table()[0], pl.UPSTREAM_CEM
    r = pl.random_plan(env, ep, cfg)
    cem_first = torch.randn(cfg.horizon, cfg.samples, cfg.action_dim,
                            generator=torch.Generator().manual_seed(pl.noise_seed(env.name, ep.index)))
    assert r.shape == (6, 10) and not torch.allclose(r.flatten()[:16], cem_first.flatten()[:16])   # 前 16 个数和张量形状无关
    assert torch.equal(r, pl.random_plan(env, ep, cfg))
    r2 = pl.random_plan(env, ep, cfg, 1)                                     # 换动作读数的第二串：和第一串、CEM 噪声都不同
    assert r2.shape == (6, 10) and not torch.allclose(r2.flatten()[:16], r.flatten()[:16])
    assert not torch.allclose(r2.flatten()[:16], cem_first.flatten()[:16])


# ---------------------------------------------------------------- 代价

def test_cost_ln_l1_is_jepa_distance_and_ln_l2_formula():
    g = torch.Generator().manual_seed(1)
    p, y = torch.randn(3, 256, 64, generator=g)*3 + 1, torch.randn(256, 64, generator=g)
    lc = LossConfig(jepa_exponent=1.0, layer_norm_epsilon=pl.LN_EPS, time_epsilon=1.0, space_epsilon=1.0,
                    time_weight=1.0, space_weight=1.0)
    assert torch.allclose(pl.planning_cost(p, y, "ln_l1"), jepa_distance(p, y.expand(3, -1, -1).contiguous(), config=lc).per_sample)
    ln = lambda x: torch.nn.functional.layer_norm(x, (64,), eps=1e-5)
    assert torch.allclose(pl.planning_cost(p, y, "ln_l2"), (ln(p) - ln(y)).square().mean((1, 2)))
    # 对整体平移和缩放不敏感（LN 空间）
    assert torch.allclose(pl.planning_cost(5*p + 2, y, "ln_l2"), pl.planning_cost(p, y, "ln_l2"), atol=1e-5)


@needs_upstream
def test_cost_matches_upstream_objective_in_ln_space():
    sys.path.insert(0, UPSTREAM)
    from evals.simu_env_planning.planning.planning.objectives import ReprTargetDistMPCObjective
    g = torch.Generator().manual_seed(2)
    p, y = torch.randn(4, 256, 32, generator=g), torch.randn(256, 32, generator=g)
    ln = lambda x: torch.nn.functional.layer_norm(x, (32,), eps=1e-5)
    obj = ReprTargetDistMPCObjective({}, target_enc=ln(y)[None], sum_all_diffs=False, alpha=0.1)
    up = obj(torch.stack([torch.zeros_like(p), ln(p)]), None)              # [T=2, B, N, E] → 取最后一步
    assert torch.allclose(up, pl.planning_cost(p, y, "ln_l2"))


def test_cost_fn_chunking_invariant():
    torch.manual_seed(0)
    spec = ev.control_spec(ev.get("pointmaze"))

    w = torch.randn(60, 8)/5                                               # 方向随特征维变：整体常数偏移会被 LN 去掉

    def model(raw, controls, duration, grid):
        s = controls.u_values.reshape(raw.shape[0], -1)
        return raw + torch.tanh(s @ w)[:, None]
    z0, zg = torch.randn(256, 8), torch.randn(256, 8)
    u = torch.randn(17, 6, 10)
    a = pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=4, tag="t")(u)
    b = pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=100, tag="t")(u)
    assert a.shape == (17,) and torch.allclose(a, b)
    assert a.std() > 1e-3 and float((a - a[0]).abs().max()) > 1e-3        # 换动作确实改变代价，分块不变才有内容
    one = pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=1, tag="t")(u)
    assert torch.allclose(a, one)


def test_action_disabled_equals_blind_row():
    """动作失效干预：模型看到的动作全置零 → 所有候选代价精确并列 → 计划只由共同噪声决定，和 blind 行逐位相同，和模型无关。"""
    spec = ev.control_spec(ev.get("wall"))
    calls = []

    def model(raw, controls, duration, grid):
        calls.append((raw.shape[0], float(controls.u_values.abs().max())))
        s = controls.u_values.reshape(raw.shape[0], -1)
        return raw + torch.tanh(s @ w[:s.shape[1]])[:, None] + 0.1          # 方向随 E 变（常数偏移会被 LN 去掉）
    g = torch.Generator().manual_seed(0)
    z0, zg, w = torch.randn(256, 8, generator=g), torch.randn(256, 8, generator=g), torch.randn(60, 8, generator=g)/5
    cfg = pl.CEMConfig(iterations=4, samples=20, elites=5)
    own = pl.cem(pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=7, tag="t"), cfg, seed=11)
    calls.clear()
    off = pl.cem(pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=7, tag="t", actions="zero"), cfg, seed=11)
    blind = pl.cem(pl.blind_cost, cfg, seed=11)
    assert calls == [(1, 0.0)]*4                                             # 每轮只前向一次，喂的动作全是 0
    assert torch.equal(off["plan"], blind["plan"]) and not torch.allclose(off["plan"], own["plan"])
    assert all(r["elite_std"] == 0 and r["min_cost"] == r["mean_sample_cost"] for r in off["rounds"])
    assert all(r["min_cost"] > 0 for r in off["rounds"]) and all(r["min_cost"] == 0 for r in blind["rounds"])
    # blind 的精英 = 稳定排序下的前 K 个样本（含第 0 个均值样本）：第一轮手算
    n = torch.randn(cfg.horizon, cfg.samples, cfg.action_dim, generator=torch.Generator().manual_seed(11))
    n[:, 0] = 0
    one = pl.cem(pl.blind_cost, pl.CEMConfig(iterations=1, samples=20, elites=5), seed=11)
    assert torch.allclose(one["plan"], n[:, :5].mean(1))
    with pytest.raises(ValueError):
        pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=7, tag="t", actions="shuffle")


def test_swap_difference_formula_and_limits():
    g = torch.Generator().manual_seed(3)
    pa, pb, za, zb = (torch.randn(256, 32, generator=g) for _ in range(4))
    ln = lambda x: torch.nn.functional.layer_norm(x, (32,), eps=pl.LN_EPS)   # noqa: E731
    out = pl.swap_difference(pa, pb, za, zb)
    dp, dz = ln(pa) - ln(pb), ln(za) - ln(zb)
    assert out["ln_l2"]["error"] == pytest.approx(float((dp - dz).square().mean()), rel=1e-6)
    assert out["ln_l1"]["error"] == pytest.approx(float((dp - dz).abs().mean()), rel=1e-6)
    assert out["ln_l2"]["real_diff"] == pytest.approx(float(dz.square().mean()), rel=1e-6)
    assert out["ln_l1"]["pred_diff"] == pytest.approx(float(dp.abs().mean()), rel=1e-6)
    blind = pl.swap_difference(pa, pa, za, zb)                               # 不看动作：两串动作预测相同 → 误差 = 真实差分
    assert all(blind[k]["error"] == blind[k]["real_diff"] and blind[k]["pred_diff"] == 0 for k in pl.COSTS)
    exact = pl.swap_difference(za, zb, za, zb)                               # 完全预测对
    assert all(exact[k]["error"] == 0 and exact[k]["pred_diff"] == exact[k]["real_diff"] for k in pl.COSTS)
    shifted = pl.swap_difference(za*3 + 1, zb*3 + 1, za, zb)                 # LN 去掉逐 token 的尺度和偏移
    assert all(shifted[k]["error"] < 1e-5 for k in pl.COSTS)
    drift = torch.randn(256, 32, generator=g)*0.01                           # 两串共有、和动作无关的小误差：差分里大部分抵消
    both = pl.swap_difference(za + drift, zb + drift, za, zb)                # （LN 逐 token 归一，不是精确抵消）
    assert both["ln_l2"]["error"] < 0.25*float(pl.planning_cost((za + drift)[None], za, "ln_l2")[0])
    with pytest.raises(ValueError):
        pl.swap_difference(pa[None], pb[None], za[None], zb[None])


# ---------------------------------------------------------------- CEM

def _quadratic(target):
    return lambda u: ((u - target)**2).sum((1, 2)).double()


def test_cem_mean_inclusion_elites_and_unbiased_std():
    cfg = pl.CEMConfig(iterations=1, samples=8, elites=3, horizon=2, executed=2)
    seen = []

    def cost(u):
        seen.append(u.clone())
        return u[:, 0, 0].double()
    out = pl.cem(cost, cfg, seed=5)
    u = seen[0]
    assert torch.equal(u[0], torch.zeros(2, 10))                           # 第 0 个样本 = μ₀ = 0
    order = torch.argsort(u[:, 0, 0])[:3]
    assert torch.allclose(out["plan"], u[order].mean(0))
    g = torch.Generator().manual_seed(5)
    noise = torch.randn(2, 8, 10, generator=g)
    noise[:, 0] = 0
    assert torch.allclose(u.permute(1, 0, 2), noise)
    # 第二轮：样本 = 第一轮精英的均值 + 无偏 std × 同一生成器接下来的噪声（std 写成有偏的就对不上）
    seen.clear()
    pl.cem(cost, pl.CEMConfig(iterations=2, samples=8, elites=3, horizon=2, executed=2), seed=5)
    first, second = seen
    elite = first[torch.argsort(first[:, 0, 0])[:3]]                       # [K, H, A]
    mean, std = elite.mean(0), elite.std(0, unbiased=True)
    noise2 = torch.randn(2, 8, 10, generator=g)                            # g 已经走过第一轮的 2×8×10 个数
    want = mean[:, None] + std[:, None]*noise2
    want[:, 0] = mean
    assert torch.allclose(second.permute(1, 0, 2), want, atol=1e-6)
    biased = mean[:, None] + elite.std(0, unbiased=False)[:, None]*noise2
    assert not torch.allclose(second.permute(1, 0, 2)[:, 1:], biased[:, 1:], atol=1e-4)


def test_cem_converges_and_is_deterministic():
    target = torch.full((6, 10), 0.7)
    cfg = pl.CEMConfig(iterations=12, samples=200, elites=10)
    a = pl.cem(_quadratic(target), cfg, seed=11)
    b = pl.cem(_quadratic(target), cfg, seed=11)
    assert torch.equal(a["plan"], b["plan"]) and a["clipped_values"] == 0
    assert (a["plan"] - target).abs().mean() < 0.25
    assert a["rounds"][-1]["min_cost"] < a["rounds"][0]["min_cost"]


@needs_upstream
def test_cem_bitwise_matches_upstream_planner():
    sys.path.insert(0, UPSTREAM)
    sys.modules.setdefault("nevergrad", types.ModuleType("nevergrad"))
    from evals.simu_env_planning.planning.planning.planner import CEMPlanner
    target = torch.linspace(-1, 1, 60).reshape(6, 10)
    cost = _quadratic(target)
    planner = CEMPlanner(unroll=lambda z, act_suffix=None: None, iterations=5, num_samples=40, horizon=6, action_dim=10,
                         var_scale=1.0, num_elites=10, local_generator=torch.Generator().manual_seed(9), num_act_stepped=6)
    planner.device = torch.device("cpu")
    planner.cost_function = lambda actions, z: cost(actions.permute(1, 0, 2)).float()
    up = planner.plan(None).actions
    ours = pl.cem(cost, pl.CEMConfig(iterations=5, samples=40, elites=10), seed=9)["plan"]
    assert torch.equal(up, ours)


def test_cem_config_guards():
    with pytest.raises(ValueError):
        pl.CEMConfig(elites=1)
    with pytest.raises(ValueError):
        pl.CEMConfig(executed=7)
    assert pl.UPSTREAM_CEM == pl.CEMConfig(30, 300, 10, 6, 1.0, 6, 10)


# ---------------------------------------------------------------- 真环境（上游 Wall、Push-T）

class _Toy(torch.nn.Module):
    def forward(self, raw, controls, duration, grid):
        # 方向随 E 变：整体常数偏移会被 LN 去掉，那样的模型在 LN 空间里等于不看动作
        return raw + 0.01*controls.u_values.sum(1)[:, :1, None]*torch.linspace(-1, 1, raw.shape[-1])


@pytest.fixture(scope="module")
def upstream():
    if not UPSTREAM:
        pytest.skip("no jepa-wms checkout")
    pytest.importorskip("gym")
    pytest.importorskip("omegaconf")
    pl.import_upstream(UPSTREAM, verify=False)
    return UPSTREAM


def _encoder(pair):
    from po_jepa.wms import encode as we
    return we.build_row_encoder("vjepa21", pair=pair, fake=True)


def test_wall_zero_row_stays_and_goal_order(upstream):
    env = ev.get("wall")
    h = pl.make_env(env)
    ep = pl.episode_table()[3]
    setup = pl.setup_episode(h, env, ep)
    init, goal = h.sample_random_init_goal_states(ep.seed)
    assert np.allclose(setup.init_state, init) and np.allclose(setup.goal_state, goal)
    assert not np.array_equal(setup.init_pair[1], setup.goal_pair[1])
    rec = pl.run_episode(h, env, ep, setup, row="zero")
    assert np.allclose(rec["final_state"], setup.init_state, atol=1e-5)
    assert rec["success"] == (np.linalg.norm(setup.init_state - setup.goal_state) < 4.5)


def test_wall_arm_episode_record(upstream):
    env = ev.get("wall")
    h = pl.make_env(env)
    ep = pl.episode_table()[0]
    rec = pl.run_episode(h, env, ep, pl.setup_episode(h, env, ep), row="lf", model=_Toy(), encoder=_encoder(False),
                         config=pl.CEMConfig(iterations=2, samples=12, elites=3))
    assert len(rec["cem_rounds"]) == 2 and len(rec["executed_physical"]) == 30 and rec["clipped_values"] == 0
    assert set(rec["mechanism"]) == set(pl.COSTS)
    assert isinstance(rec["success"], bool)
    # 共同动作读数：回到同一起点、用 random 行的同一串动作真跑，终点必须和 random 行自己跑出来的逐位相同
    assert set(rec["common_action"]) == set(pl.COSTS) | {"final_state"}
    setup = pl.setup_episode(h, env, ep)
    ref = pl.run_episode(h, env, ep, setup, row="random")
    assert rec["common_action"]["final_state"] == ref["final_state"]
    assert ref["plan_model_units"] == pl.random_plan(env, ep, pl.UPSTREAM_CEM).tolist()
    # 独立重算共同动作读数：同一起点真跑 random 行的动作，编码终点对，和模型预测比
    enc = _encoder(False)
    setup = pl.setup_episode(h, env, ep)
    common = pl.random_plan(env, ep, pl.UPSTREAM_CEM)
    obs, _, _, _ = h.step_multiple(pl.to_physical(common, env))
    z_end = pl.encode_pair(enc, env, (pl._frame(obs[-6]), pl._frame(obs[-1])), "cpu")
    z0 = pl.encode_pair(enc, env, setup.init_pair, "cpu")
    ctl = pl.candidate_controls(common[None].contiguous(), ev.control_spec(env), "cpu", ("t",))
    pred = _Toy()(z0[None], ctl, torch.tensor([6.0], dtype=torch.float64), pl.regular_grid(16, 16))
    for k in pl.COSTS:
        assert rec["common_action"][k]["predicted_to_reached"] == pytest.approx(float(pl.planning_cost(pred, z_end, k)[0]), rel=1e-6)
    # 换动作读数：第二串随机动作从同一起点真跑，独立重算差分误差
    setup = pl.setup_episode(h, env, ep)
    other = pl.random_plan(env, ep, pl.UPSTREAM_CEM, 1)
    obs_b, _, _, infos_b = h.step_multiple(pl.to_physical(other, env))
    assert rec["action_swap"]["final_state_b"] == pl._state(infos_b[-1]["state"]).tolist()
    assert rec["action_swap"]["final_state_b"] != rec["common_action"]["final_state"]
    z_b = pl.encode_pair(enc, env, (pl._frame(obs_b[-6]), pl._frame(obs_b[-1])), "cpu")
    ctl_b = pl.candidate_controls(other[None].contiguous(), ev.control_spec(env), "cpu", ("t",))
    pred_b = _Toy()(z0[None], ctl_b, torch.tensor([6.0], dtype=torch.float64), pl.regular_grid(16, 16))
    want = pl.swap_difference(pred[0], pred_b[0], z_end, z_b)
    for k in pl.COSTS:
        for q in ("error", "real_diff", "pred_diff"):
            assert rec["action_swap"][k][q] == pytest.approx(want[k][q], rel=1e-6)
        assert rec["action_swap"][k]["real_diff"] > 0
    # blind 行和动作失效干预：计划逐位相同，都等于常数代价的 CEM；干预只对训练臂开放
    cfg = pl.CEMConfig(iterations=2, samples=12, elites=3)
    blind = pl.run_episode(h, env, ep, pl.setup_episode(h, env, ep), row="blind", config=cfg)
    off = pl.run_episode(h, env, ep, pl.setup_episode(h, env, ep), row="lf", model=_Toy(), encoder=enc, config=cfg, actions="zero")
    assert blind["plan_model_units"] == off["plan_model_units"] == pl.cem(pl.blind_cost, cfg, seed=blind["noise_seed"])["plan"].tolist()
    assert blind["final_state"] == off["final_state"] and off["actions"] == "zero" and rec["actions"] == "own"
    assert blind["plan_model_units"] != rec["plan_model_units"]
    with pytest.raises(ValueError):
        pl.run_episode(h, env, ep, pl.setup_episode(h, env, ep), row="random", actions="zero")


def test_pusht_expert_plan_reaches_goal(upstream, monkeypatch):
    """专家动作按 [H,10] 写成计划交给执行：终点必须就是目标（核对动作顺序、反归一化和目标生成同一套）。"""
    env = ev.get("pusht")
    h = pl.make_env(env)
    rng = np.random.default_rng(0)
    n, T = 3, 60
    states = np.zeros((n, T, 7))
    states[:, :, :5] = [250., 250., 300., 300., 0.3]
    actions = rng.normal(0, 0.2, size=(n, T, 2))*100                        # 文件值（×100）
    val = (states, actions, np.full(n, T), ["T"]*n)
    table = pl.episode_table()
    draws = pl.pusht_dset_draws(table, [T]*n)
    ep = table[5]
    setup = pl.setup_episode(h, env, ep, pusht_val=val, draws=draws)
    traj, off = draws[ep.index]
    expert = pl.pusht_expert_actions(actions[traj, off:off + 30])
    plan = ((expert - torch.tensor(env.action_mean))/torch.tensor(env.action_std)).reshape(6, 10)
    monkeypatch.setattr(pl, "cem", lambda fn, cfg, seed: {"plan": plan, "rounds": [], "clipped_values": 0})
    rec = pl.run_episode(h, env, ep, setup, row="lf", model=_Toy(), encoder=_encoder(True))
    assert rec["success"] and rec["state_dist"] < 1e-3
    setup = pl.setup_episode(h, env, ep, pusht_val=val, draws=draws)
    ref = pl.run_episode(h, env, ep, setup, row="random")
    assert rec["common_action"]["final_state"] == ref["final_state"]   # Push-T 回起点（含形状、步数上限）也对
    assert np.allclose(setup.init_state[:5], states[traj, off, :5])


# ---------------------------------------------------------------- 结果文件

def _fake_runner(calls):
    def fake(h, e, ep, s, *, row, cost="ln_l2", actions="own", **k):
        calls.append(ep.index)
        arm = row in pl.ARMS
        return {"schema": pl.SCHEMA, "env": e.name, "row": row, "episode": ep.index, "ep_seed": ep.seed, "rank": ep.rank,
                "local_seed": ep.local_seed, "cost": cost if arm else None, "actions": actions if arm else None,
                "success": True, "position_diff": 0.0, "eps_used": k.get("eps")}
    return fake


def test_run_resume_and_identity_guard(tmp_path, monkeypatch):
    env = ev.get("wall")
    calls = []
    monkeypatch.setattr(pl, "setup_episode", lambda h, e, ep, **k: ep)
    monkeypatch.setattr(pl, "run_episode", _fake_runner(calls))
    table = pl.episode_table()
    pl.run(env, row="zero", episodes=table[:50], env_handle=None, out_dir=tmp_path, identity={"row": "zero"})
    pl.run(env, row="zero", episodes=table, env_handle=None, out_dir=tmp_path, identity={"row": "zero"}, chunk=7)   # 换分块可续
    assert calls == list(range(96))
    got = pl.read_run(tmp_path)
    assert len(got["episodes"]) == 96 and all(r["run_sha256"] == got["run_sha256"] for r in got["episodes"])
    with pytest.raises(SystemExit):
        pl.run(env, row="zero", episodes=table, env_handle=None, out_dir=tmp_path, identity={"row": "other"})
    with pytest.raises(SystemExit):                                         # CEM 配置变了
        pl.run(env, row="zero", episodes=table, env_handle=None, out_dir=tmp_path, identity={"row": "zero"},
               config=pl.CEMConfig(iterations=1))
    with pytest.raises(ValueError):                                         # 不是标准回合表里的回合
        pl.run(env, row="zero", episodes=(pl.Episode(0, 0, 1, 12345),), env_handle=None, out_dir=tmp_path/"x", identity={})


def test_run_fingerprint_binds_eps_and_task_data(tmp_path, monkeypatch):
    """Codex WMS-c1 F1：同一目录不能混进不同 eps、不同任务数据的回合。"""
    calls = []
    monkeypatch.setattr(pl, "setup_episode", lambda h, e, ep, **k: ep)
    monkeypatch.setattr(pl, "run_episode", _fake_runner(calls))
    table = pl.episode_table()
    wall, pusht = ev.get("wall"), ev.get("pusht")
    kw = dict(row="lf", env_handle=None, identity={"row": "lf"}, model=object(), encoder=object())
    pl.run(wall, episodes=table[:1], out_dir=tmp_path/"a", **kw)
    with pytest.raises(SystemExit):
        pl.run(wall, episodes=table[1:2], out_dir=tmp_path/"a", eps=0.1, **kw)
    with pytest.raises(SystemExit):
        pl.run(wall, episodes=table[1:2], out_dir=tmp_path/"a", actions="zero", **kw)
    with pytest.raises(SystemExit):
        pl.run(wall, episodes=table[1:2], out_dir=tmp_path/"a", cost="ln_l1", **kw)
    assert calls == [0]
    head = json.loads((tmp_path/"a"/"run.json").read_text())
    assert head["eps"] == pl.LN_EPS and head["trace"]["chunk"] == 100 and head["episode_table_sha256"] == pl.table_sha256()
    # Push-T：必须登记 val 划分的身份；换了数据或形状表就不是同一次运行
    with pytest.raises(ValueError):
        pl.run(pusht, episodes=table[:1], out_dir=tmp_path/"p", **kw)
    task = pl.pusht_task("a"*64, ["T", "T"], "all-T")
    pl.run(pusht, episodes=table[:1], out_dir=tmp_path/"p", task=task, **kw)
    for other in (pl.pusht_task("b"*64, ["T", "T"], "all-T"), pl.pusht_task("a"*64, ["T", "L"], "c"*64)):
        with pytest.raises(SystemExit):
            pl.run(pusht, episodes=table[1:2], out_dir=tmp_path/"p", task=other, **kw)
    # 回合文件来自另一次运行（run.json 被换过）：续跑拒绝
    rec = tmp_path/"a"/"episodes"/"ep000.json"
    rec.write_text(json.dumps({**json.loads(rec.read_text()), "run_sha256": "0"*64}))
    with pytest.raises(SystemExit):
        pl.run(wall, episodes=table[:2], out_dir=tmp_path/"a", **kw)


def test_load_pusht_val_reports_task_identity(tmp_path):
    """Push-T 的回合来自 WMS-a 的 val.npz 和形状表：读出来的 task 身份随数据、形状表变化。"""
    import pickle
    import test_wms_data as wa
    from po_jepa.wms import encode as we
    env = ev.get("pusht")
    wa.make_pusht(tmp_path)
    index = we.prepare(env, tmp_path, tmp_path/"out")
    val, lengths, task = pl.load_pusht_val(tmp_path/"out", tmp_path)
    assert lengths == [14, 21, 19] and val[3] == ["T"]*3 and val[0].shape[0] == 3
    assert task == pl.pusht_task(index["npz_sha256"]["val"], ["T"]*3, "all-T") and task["goal_source"] == "dset"
    shapes_file = tmp_path/env.root/"val"/"shapes.pkl"
    shapes_file.write_bytes(pickle.dumps(["T", "L", "T"]))
    val2, _, task2 = pl.load_pusht_val(tmp_path/"out", tmp_path)
    assert val2[3] == ["T", "L", "T"] and task2["shapes_sha256"] != task["shapes_sha256"]
    assert task2["shapes_source"] != "all-T" and task2["val_npz_sha256"] == task["val_npz_sha256"]
    assert pl.load_pusht_val(tmp_path/"out", None)[2] == task               # 不给 data-root：全按 T


def test_read_run_rejects_foreign_or_nonstandard_episodes(tmp_path, monkeypatch):
    """Codex WMS-c1 F2：回合的 schema、动作模式、代价、种子和运行或标准回合表不符，读取时拒绝。"""
    monkeypatch.setattr(pl, "setup_episode", lambda h, e, ep, **k: ep)
    monkeypatch.setattr(pl, "run_episode", _fake_runner([]))
    table = pl.episode_table()
    pl.run(ev.get("wall"), row="lf", episodes=table, env_handle=None, out_dir=tmp_path, identity={"row": "lf"},
           model=object(), encoder=object())
    assert len(pl.read_run(tmp_path)["episodes"]) == 96
    path = tmp_path/"episodes"/"ep007.json"
    good = json.loads(path.read_text())
    for key, value in (("schema", "wrong"), ("actions", "zero"), ("cost", "ln_l1"), ("ep_seed", -999), ("rank", 5),
                       ("local_seed", 6001), ("row", "tf"), ("env", "pusht"), ("run_sha256", "0"*64)):
        path.write_text(json.dumps({**good, key: value}))
        with pytest.raises(ValueError):
            pl.read_run(tmp_path)
    path.write_text(json.dumps(good))
    head_file = tmp_path/"run.json"
    head = json.loads(head_file.read_text())
    for key, value in (("schema", "wrong"), ("eps", 0.1), ("cem", {**head["cem"], "iterations": 1}),
                       ("episode_table_sha256", "0"*64)):
        head_file.write_text(json.dumps({**head, key: value}))             # 改了 run.json：指纹和回合文件对不上
        with pytest.raises(ValueError):
            pl.read_run(tmp_path)
    head_file.write_text(json.dumps({k: v for k, v in head.items() if k != "task"}))
    with pytest.raises(ValueError):
        pl.read_run(tmp_path)
    head_file.write_text(json.dumps({**head, "trace": {"chunk": 3}}))      # trace 不进指纹
    assert pl.read_run(tmp_path)["run_sha256"] == pl.run_fingerprint(head)


# ---------------------------------------------------------------- 汇总和判定

def test_paired_bootstrap_basics():
    a = np.ones((3, 96)); b = np.zeros((3, 96))
    s = pr.paired_bootstrap(a, b)
    assert s["D"] == 1 and s["p"] == 0 and s["per_seed"] == [1, 1, 1]
    s = pr.paired_bootstrap(b, b)
    assert s["D"] == 0 and s["p"] == 1
    rng = np.random.default_rng(0)
    x, y = (rng.random((2, 96)) < .5).astype(float), (rng.random((2, 96)) < .5).astype(float)
    u, v = pr.paired_bootstrap(x, y), pr.paired_bootstrap(y, x)
    assert u["D"] == -v["D"] and abs(u["p"] - v["p"]) < 0.02


def test_holm_stepdown():
    assert pr.holm({"a": 0.01, "b": 0.02, "c": 0.04}) == {"a": True, "b": True, "c": True}   # .01≤.05/3, .02≤.05/2, .04≤.05
    assert pr.holm({"a": 0.01, "b": 0.03, "c": 0.04}) == {"a": True, "b": False, "c": False}  # .03>.05/2，之后全停
    assert pr.holm({"a": 0.03, "b": 0.001}) == {"a": True, "b": True}
    assert pr.holm({"a": 0.2, "b": 0.001, "c": 0.02}) == {"a": False, "b": True, "c": True}
    assert pr.holm({"a": 0.03, "b": 0.026}) == {"a": False, "b": False}     # .026 > .05/2


def test_contrast_outcome_needs_holm_and_every_seed():
    assert pr.contrast_outcome({"D": .1, "per_seed": [.1, .2]}, True) == "win"
    assert pr.contrast_outcome({"D": .1, "per_seed": [.1, -.01]}, True) == "inconclusive"
    assert pr.contrast_outcome({"D": .1, "per_seed": [.1, .2]}, False) == "inconclusive"
    assert pr.contrast_outcome({"D": -.1, "per_seed": [-.1, -.2]}, True) == "loss"
    assert pr.contrast_outcome({"D": .1, "per_seed": [.1]}, True) == "inconclusive"


def test_verdict_table():
    W, L, I = "win", "loss", "inconclusive"
    env = lambda inf, a, b: {"informative": inf, "outcomes": {"lf-tf": a, "lf-jepa_wm": b}}
    assert pr.verdict({"x": env(True, W, W), "y": env(True, W, W), "z": env(False, I, I)}) == "supported"
    assert pr.verdict({"x": env(True, W, W), "y": env(True, W, I)}) == "partial"
    assert pr.verdict({"x": env(True, W, W), "y": env(False, W, W)}) == "undetermined"
    assert pr.verdict({"x": env(True, I, L), "y": env(False, I, I)}) == "reversed"   # 输不被“无法判定”盖住
    assert pr.verdict({"x": env(True, W, I), "y": env(False, L, I)}) == "mixed"
    assert pr.verdict({"x": env(True, I, I), "y": env(True, I, I)}) == "not_supported"
    assert pr.verdict({"x": env(True, I, L), "y": env(True, I, I)}) == "reversed"
    assert pr.verdict({"x": env(True, W, W), "y": env(True, W, W), "z": env(False, L, I)}) == "mixed"
    assert pr.verdict({"x": env(True, I, I), "y": env(True, I, I), "z": env(False, W, W)}) == "not_supported"
    one = lambda inf, a: {"informative": inf, "outcomes": {"lf-tf": a}}
    assert pr.verdict({"x": one(True, W), "y": one(True, W)}) == "partial"   # 缺一个基线不能判“支持”


def _h(label):
    """测试里的“SHA”：标签的 sha256（缺失用 None 表示，保持 None）。"""
    import hashlib
    return None if label is None else hashlib.sha256(str(label).encode()).hexdigest()


SOURCE_HASHES = {s: (None if s in pr.OPTIONAL_SOURCES else _h(s)) for s in pl.SOURCES}


def _write_run(path, env, row, records, *, seed=None, actions="own", cost="ln_l2", cem=None, encoder="enc", scale="base",
               checkpoint=None, task=None, train_sources="src", calibration="cal", trained_encoder=None, eps=pl.LN_EPS,
               head_row=None, head_overrides=None):
    """按真实格式写一次运行（run.json + 96 个回合文件，指纹用 planning.run_fingerprint 算）。records(e) → 回合的结果字段。"""
    arm = row in pl.ARMS
    identity = {"row": row}
    if arm:
        identity.update(train_seed=seed, encoder={"name": encoder},
                        model={"arm": row, "env": env, "seed": seed, "encoder": encoder, "scale": scale, "updates": 2000,
                               "checkpoint_sha256": _h(checkpoint or f"{row}-{seed}"), "sources_sha256": _h(train_sources),
                               "calibration_sha256": _h(calibration),
                               "encoder_identity": {"name": encoder} if trained_encoder is None else trained_encoder})
    if task is None:
        task = ({**pl.pusht_task("a"*64, ["T"], "all-T"), "draws_sha256": "d"*64} if env == "pusht"
                else {"goal_source": "random_state"})
    head = {"schema": pl.RUN_SCHEMA, "env": env, "row": head_row or row, "cost": cost if arm else None,
            "actions": actions if arm else None, "eps": eps if arm else None,
            "cem": cem or dataclasses.asdict(pl.UPSTREAM_CEM), "identity": identity,
            "task": task, "episode_table_sha256": pl.table_sha256(),
            "upstream_commit": ev.UPSTREAM_COMMIT, "sources": dict(SOURCE_HASHES)}
    head.update(head_overrides or {})
    mark = pl.run_fingerprint(head)
    (path/"episodes").mkdir(parents=True)
    (path/"run.json").write_text(json.dumps(head))
    for e in pl.episode_table():
        (path/"episodes"/f"ep{e.index:03d}.json").write_text(json.dumps(
            {"schema": pl.SCHEMA, "run_sha256": mark, "env": env, "row": head["row"], "cost": head["cost"], "actions": head["actions"],
             "episode": e.index, "rank": e.rank, "local_seed": e.local_seed, "ep_seed": e.seed,
             "init_state": [float(e.index), 1.0], "goal_state": [2.0, float(e.index)], **records(e)}))
    return head


def _summary_root(tmp_path, env="wall"):
    """三臂 × 3 个种子（tf 缺种子 1704）+ random、zero、blind + lf 的动作置零干预。"""
    rng = np.random.default_rng(1)
    blind_plans = {e.index: [[float(e.index), 0.5]] for e in pl.episode_table()}

    def rec(p, *, arm=False, err=0.0, share=1.0, plans=None):
        def make(e):
            real = 1.0 + rng.random()
            out = {"success": bool(rng.random() < p), "position_diff": 1.0 + err + rng.random(),
                   "plan_model_units": (plans or {}).get(e.index, [[rng.random()]])}
            if env == "pusht":
                out["angle_diff"] = 0.1 + err + rng.random()
            if arm:
                out.update({blk: {k: {"predicted_to_reached": err + rng.random()} for k in pl.COSTS}
                            for blk in ("mechanism", "common_action")})
                out["action_swap"] = {k: {"error": real*share, "real_diff": real, "pred_diff": real*(1 - share)} for k in pl.COSTS}
                out["cem_rounds"] = [{"min_cost": 2.0 - i + err} for i in range(2)]
                out["clipped_values"] = 1
            return out
        return make
    base = tmp_path/env
    for seed in (1703, 1704, 1705):
        _write_run(base/"lf"/f"seed{seed}"/"ln_l2", env, "lf", rec(.9, arm=True, share=.25), seed=seed)   # 换动作相对误差 0.25
        _write_run(base/"lf"/f"seed{seed}"/"ln_l2-actzero", env, "lf",
                   rec(.05, arm=True, plans=blind_plans if seed != 1705 else None), seed=seed, actions="zero")
        if seed != 1704:                                                    # tf 的种子 1704 训练失败：按编号配对用 1703、1705
            _write_run(base/"tf"/f"seed{seed}"/"ln_l2", env, "tf", rec(.3, arm=True, err=1.0), seed=seed)
        _write_run(base/"jepa_wm"/f"seed{seed}"/"ln_l2", env, "jepa_wm", rec(.3, arm=True, err=1.0), seed=seed)
    _write_run(base/"random", env, "random", rec(.05))
    _write_run(base/"zero", env, "zero", rec(.02))
    _write_run(base/"blind", env, "blind", rec(.4, plans=blind_plans))
    return base


def test_summarize_end_to_end(tmp_path):
    _summary_root(tmp_path)
    rep = pr.summarize(tmp_path, envs=("wall",))
    w = rep["envs"]["wall"]
    assert rep["family_size"] == 2 and w["informative"] and len(rep["report_source_sha256"]) == 64
    assert len(w["contrasts"]["lf-tf"]["per_seed"]) == 2 and len(w["contrasts"]["lf-jepa_wm"]["per_seed"]) == 3
    assert all(c["outcome"] == "win" for c in w["contrasts"].values())
    assert rep["verdict"] == "undetermined"                                  # 只有一个有信息的环境
    m = w["mechanism"]
    assert m["common_action/ln_l2/lf-tf"]["ci95"][1] < 0 and m["mechanism/ln_l1/lf-jepa_wm"]["ci95"][1] < 0
    act = w["actions"]
    lf_rate, blind_rate = w["table"]["lf"]["success"], w["table"]["blind"]["success"]
    assert act["vs_blind"]["lf"]["D"] == pytest.approx(lf_rate - blind_rate) and act["vs_blind"]["lf"]["ci95"][0] > 0
    assert act["blind_vs_random"]["D"] == pytest.approx(blind_rate - w["table"]["random"]["success"]) and blind_rate > 0.25
    assert act["disabled_equals_blind"] == {"lf": {1703: True, 1704: True, 1705: False}}
    assert act["swap"]["ln_l2/lf"]["relative_error"]["R"] == pytest.approx(0.25)
    assert act["swap"]["ln_l2/lf"]["relative_error"]["estimable"] and act["swap"]["ln_l2/lf"]["relative_error"]["ci95"][1] < 1
    assert act["swap"]["ln_l2/lf"]["response_ratio"]["R"] == pytest.approx(0.75)
    assert act["swap"]["ln_l1/tf"]["relative_error"]["R"] == pytest.approx(1.0)
    assert act["swap"]["ln_l2/lf-tf"]["ci95"][1] < 0 and act["swap"]["ln_l2/lf-jepa_wm"]["D"] < 0
    assert w["table"]["blind"]["seeds"] == 1
    # 次要统计（Codex WMS-c1 F6）：终点位置差的配对比较、A3 对 A6、各臂对 zero、CEM 曲线和截断计数
    sec = w["secondary"]
    assert sec["position_diff"]["lf-tf"]["ci95"][1] < 0 and sec["position_diff"]["lf-jepa_wm"]["D"] == pytest.approx(
        sec["position_diff"]["lf"] - sec["position_diff"]["jepa_wm"])
    assert "angle_diff" not in sec and abs(sec["success"]["tf-jepa_wm"]["D"]) < 0.2
    assert sec["success"]["lf-zero"]["D"] == pytest.approx(lf_rate - w["table"]["zero"]["success"])
    assert sec["cem"]["lf"] == {"min_cost_by_round": [2.0, 1.0], "clipped_values": 3*96}
    assert sec["cem"]["tf"]["min_cost_by_round"] == [3.0, 2.0] and sec["cem"]["tf"]["clipped_values"] == 2*96


def test_summarize_pusht_reports_angle_difference(tmp_path):
    _summary_root(tmp_path, "pusht")
    sec = pr.summarize(tmp_path, envs=("pusht",))["envs"]["pusht"]["secondary"]
    assert sec["angle_diff"]["lf-tf"]["ci95"][1] < 0 and sec["angle_diff"]["lf"] < sec["angle_diff"]["tf"]
    # Codex WMS-c1-fix1 R5：次要对比的 per_seed 按种子编号对齐（tf 缺 1704），和主对比相同
    stat = sec["position_diff"]["lf-tf"]
    assert stat["per_seed_ids"] == [1703, 1705] and len(stat["per_seed"]) == 2


def test_secondary_per_seed_pairs_by_seed_id():
    """R5：位置对齐和编号对齐给出不同答案的构造（lf 有 1703、1705，tf 有 1704、1705）。"""
    def run(vals):
        return {"episodes": [{"success": True, "position_diff": v} for v in vals]}
    found = {"arms": {"lf": {1703: run([0.2]*96), 1705: run([0.5]*96)},
                      "tf": {1704: run([0.1]*96), 1705: run([0.4]*96)}}, "refs": {}}
    arms = {a: np.stack([pr.outcomes(r) for r in runs.values()]) for a, runs in found["arms"].items()}
    for a in found["arms"]:
        for r in found["arms"][a].values():
            for e in r["episodes"]:
                e["cem_rounds"], e["clipped_values"] = [{"min_cost": 0.0}], 0
    sec = pr.secondary(found, arms, resamples=200)
    assert sec["position_diff"]["lf-tf"]["per_seed_ids"] == [1705]
    assert sec["position_diff"]["lf-tf"]["per_seed"] == pytest.approx([0.1])


def test_report_json_is_strict(tmp_path, capsys):
    """R6：无界区间端点写成 "+inf"，不可估计仍是 null；整份报告能被严格 JSON 读回。"""
    assert pr.json_safe({"ci95": [0.31, math.inf], "none": None, "x": np.float64(0.5)}) == \
        {"ci95": [0.31, "+inf"], "none": None, "x": 0.5}
    with pytest.raises(ValueError):
        pr.json_safe([math.nan])
    _summary_root(tmp_path)
    out = tmp_path/"report.json"
    assert pr.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    capsys.readouterr()
    json.loads(out.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_planning_sources_cover_the_encoding_path():
    """R1：运行指纹的源码清单对 planning.py、encode.py 的直接 import 封闭（训练登记管的 wms/training.py 除外），
    并包括编码器实现；改其中任何一个文件，指纹都变。"""
    import ast
    root = pl.ROOT
    def direct(rel):
        """rel 里 from-import 的 po_jepa 模块（含相对导入；导入的名字是子模块时取子模块，包括还不存在的 encoders）。"""
        package = ".".join(Path(rel).parts[1:-1])
        mods = set()
        for n in ast.walk(ast.parse((root/rel).read_text(encoding="utf-8"))):
            if not isinstance(n, ast.ImportFrom):
                continue
            base = package.split(".")[:len(package.split(".")) - n.level + 1] if n.level else []
            module = ".".join(base + ([n.module] if n.module else []))
            if not module.startswith("po_jepa"):
                continue
            is_package = (root/"src"/module.replace(".", "/")).is_dir()
            for a in n.names:
                mods.add(f"{module}.{a.name}" if is_package else module)
        return {"src/" + m.replace(".", "/") + ".py" for m in mods} - {"src/po_jepa/wms/training.py"}
    need = direct("src/po_jepa/wms/planning.py") | direct("src/po_jepa/wms/encode.py") | direct("src/po_jepa/tubelet_probe.py")
    assert need <= set(pl.SOURCES), need - set(pl.SOURCES)
    for f in ("src/po_jepa/vjepa.py", "src/po_jepa/tubelet_probe.py", "tools/encode_v7.py", "src/po_jepa/encoders.py"):
        assert f in pl.SOURCES
    hashes = pl.source_hashes()
    assert all(hashes[f] for f in pl.SOURCES if (root/f).is_file())
    head = {k: None for k in pl.FINGERPRINT_KEYS}
    a = pl.run_fingerprint({**head, "sources": hashes})
    b = pl.run_fingerprint({**head, "sources": {**hashes, "src/po_jepa/vjepa.py": "0"*64}})
    assert a != b


def test_same_encoder_requires_registered_identity():
    """R2：规划时建的编码器必须和检查点训练时登记的编码器相同；没有登记也不行。"""
    built = {"name": "vjepa21", "checkpoint_sha256": "a", "preprocess_sha256": "p"}
    assert pl.same_encoder(built, dict(reversed(list(built.items()))))
    assert not pl.same_encoder(built, {**built, "name": "vjepa2"})
    assert not pl.same_encoder(built, None) and not pl.same_encoder(built, {})


def test_collect_rejects_mixed_protocols(tmp_path):
    """Codex WMS-c1 F2：不同配置、错标身份、不同任务的运行不能进同一张表。每种情况单独改一个运行再读。"""
    base = _summary_root(tmp_path)
    pr.collect(tmp_path, "wall")
    target = base/"tf"/"seed1703"/"ln_l2"
    ok = lambda e: {"success": True, "position_diff": 1.0, "plan_model_units": [[0.0]]}     # noqa: E731

    def redo(**kw):
        import shutil
        shutil.rmtree(target)
        return _write_run(target, kw.pop("env", "wall"), kw.pop("row", "tf"), kw.pop("records", ok), **{"seed": 1703, **kw})
    cases = {"cem": dict(cem={**dataclasses.asdict(pl.UPSTREAM_CEM), "iterations": 1, "samples": 2, "elites": 2}),
             "encoder": dict(encoder="other"), "scale": dict(scale="1m"), "train seed": dict(seed=99),
             "duplicate checkpoint": dict(checkpoint="lf-1703"), "task": dict(task={"goal_source": "dset"}),
             "training code": dict(train_sources="later commit"), "calibration": dict(calibration="another"),
             "actions": dict(actions="zero"), "cost": dict(cost="ln_l1"), "row": dict(row="jepa_wm"), "env": dict(env="pusht")}
    for name, kw in cases.items():
        redo(**kw)
        with pytest.raises(ValueError):
            pr.collect(tmp_path, "wall")
    for kw in (dict(train_sources=None), dict(calibration=None)):                            # 缺了不能当成“相同”
        redo(**kw)
        with pytest.raises(ValueError, match="没有记训练源码、标定或检查点的 SHA"):
            pr.collect(tmp_path, "wall")
    redo(records=lambda e: {**ok(e), "init_state": [float(e.index) + (e.index == 40), 1.0]})   # 某个回合的起点不同
    with pytest.raises(ValueError, match="init_state at episode 40"):
        pr.collect(tmp_path, "wall")
    redo(records=lambda e: {**ok(e), "goal_state": [2.0 + 1e-9, float(e.index)]})            # 浮点末位差放行
    pr.collect(tmp_path, "wall")
    # Codex WMS-c1-fix1 R2、R3：缺字段、错标行、编码器和训练时不同，都不能当成“各运行一致”放行
    r3 = {"eps missing": (dict(eps=None), "LN eps"), "scale missing": (dict(scale=None), "规模档"),
          "row mislabelled": (dict(head_row="lf", checkpoint="tf-x"), "行和目录名"),
          "encoder not registered": (dict(trained_encoder={}), "编码器"),
          "encoder differs from training": (dict(trained_encoder={"name": "vjepa2"}), "编码器")}
    for name, (kw, msg) in r3.items():
        redo(**kw)
        with pytest.raises(ValueError, match=msg):
            pr.collect(tmp_path, "wall")
    redo()
    pr.collect(tmp_path, "wall")
    import shutil
    zero_ref = base/"zero"
    for bad in ({"cost": "ln_l1"}, {"actions": "zero"}, {"eps": pl.LN_EPS}):   # 指纹、回合文件都一致，只有参照行的守卫能拦
        shutil.rmtree(zero_ref)
        _write_run(zero_ref, "wall", "zero", ok, head_overrides=bad)
        pl.read_run(zero_ref)
        with pytest.raises(ValueError, match="参照行的 cost、actions、eps 必须是 null"):
            pr.collect(tmp_path, "wall")
    shutil.rmtree(zero_ref)
    _write_run(zero_ref, "wall", "zero", ok)
    pr.collect(tmp_path, "wall")
    # 干预运行必须和主运行是同一个检查点
    off = base/"lf"/"seed1703"/"ln_l2-actzero"
    shutil.rmtree(off)
    _write_run(off, "wall", "lf", ok, seed=1703, actions="zero", checkpoint="someone-else")
    with pytest.raises(ValueError, match="different checkpoint"):
        pr.collect(tmp_path, "wall")
    shutil.rmtree(off)                                                    # 换回正确的干预运行
    _write_run(off, "wall", "lf", ok, seed=1703, actions="zero")
    pr.collect(tmp_path, "wall")
    # Codex WMS-c1-fix2 F1：所有运行带同一个坏值也不能当成“一致”。每次把全部运行改成同一个坏值再读。
    import itertools
    def all_runs():
        return [p.parent for p in base.glob("**/run.json")]
    originals = {p: (p/"run.json").read_text() for p in all_runs()}
    def rewrite_all(**changes):
        for p, text in originals.items():
            head = {**json.loads(text), **changes}
            (p/"run.json").write_text(json.dumps(head))
            mark = pl.run_fingerprint(head)
            for f in (p/"episodes").glob("*.json"):
                (f.write_text(json.dumps({**json.loads(f.read_text()), "run_sha256": mark})))
    for bad in (dict(cem=None), dict(upstream_commit=None), dict(sources=None), dict(sources={"x": "y"}),
                dict(sources={**SOURCE_HASHES, "src/po_jepa/vjepa.py": True})):
        rewrite_all(**bad)
        with pytest.raises(ValueError):
            pr.collect(tmp_path, "wall")
    rewrite_all()
    pr.collect(tmp_path, "wall")
    for k, bad in itertools.product(("sources_sha256", "calibration_sha256"), (True, 1, "src")):
        redo(**{"train_sources" if k == "sources_sha256" else "calibration": "x"})
        head = json.loads((target/"run.json").read_text())
        head["identity"]["model"][k] = bad
        (target/"run.json").write_text(json.dumps(head))
        mark = pl.run_fingerprint(head)
        for f in (target/"episodes").glob("*.json"):
            f.write_text(json.dumps({**json.loads(f.read_text()), "run_sha256": mark}))
        with pytest.raises(ValueError, match="SHA"):
            pr.collect(tmp_path, "wall")
    redo()
    pr.collect(tmp_path, "wall")
    # R4：没有对应主运行的干预运行不收
    _write_run(base/"lf"/"seed1709"/"ln_l2-actzero", "wall", "lf", ok, seed=1709, actions="zero")
    with pytest.raises(ValueError, match="without its main run"):
        pr.collect(tmp_path, "wall")


def test_ratio_bootstrap():
    r = pr.ratio_bootstrap(np.array([[1., 2., 3.], [3., 2., 1.]]), np.array([4., 4., 4.]))
    assert r["R"] == pytest.approx(0.5) and r["ci95"] == pytest.approx([0.5, 0.5]) and r["zero_denominator_fraction"] == 0
    g = np.random.default_rng(0)
    den = g.random(96) + 0.5
    r = pr.ratio_bootstrap(den*0.3 + g.normal(0, .02, 96).clip(-.1, .1), den)
    assert r["ci95"][0] < 0.3 < r["ci95"][1] and r["ci95"][1] - r["ci95"][0] < 0.05
    # 总量之比，不是逐回合比值的平均：分母接近 0 的回合不能主导
    assert pr.ratio_bootstrap(np.array([1., 1., 1e-6]), np.array([2., 2., 1e-9]))["R"] == pytest.approx(0.5, rel=1e-5)
    # Codex WMS-c1 F3：重抽到分母总量为 0 的样本记成 +∞，不丢掉。这个例子里有三成多的重抽分母为 0，上界必须是 +∞
    den = np.zeros(96); den[0] = 1.0
    num = np.full(96, 0.01); num[0] = 0.0
    r = pr.ratio_bootstrap(num, den)
    assert r["R"] == pytest.approx(0.95) and r["estimable"] and r["ci95"][1] == np.inf
    assert r["zero_denominator_fraction"] == pytest.approx((95/96)**96, abs=0.02)
    # 总分母为 0：不可估计，不抛异常
    assert pr.ratio_bootstrap(np.ones(5), np.zeros(5)) == {"R": None, "ci95": None, "estimable": False,
                                                           "zero_denominator_fraction": 1.0}
    with pytest.raises(ValueError):
        pr.ratio_bootstrap(np.array([1., -1.]), np.array([1., 1.]))


def test_swap_report_survives_no_real_difference(tmp_path):
    """两串动作在所有回合都到同一个终点（真实差分全为 0）：相对误差不可估计，主判定照常输出。"""
    base = _summary_root(tmp_path)
    for run in base.glob("*/seed*/ln_l2"):
        for f in (run/"episodes").glob("ep*.json"):
            rec = json.loads(f.read_text())
            rec["action_swap"] = {k: {"error": 0.0, "real_diff": 0.0, "pred_diff": 0.0} for k in pl.COSTS}
            f.write_text(json.dumps(rec))
    w = pr.summarize(tmp_path, envs=("wall",))["envs"]["wall"]
    assert w["actions"]["swap"]["ln_l2/lf"]["relative_error"]["estimable"] is False
    assert all(c["outcome"] == "win" for c in w["contrasts"].values())


def test_cli_refuses_encoder_different_from_training(tmp_path, monkeypatch):
    """R2：命令行在规划前核对编码器身份和检查点登记的 encoder_identity，不同或缺失就退出，不写结果；相同才往下跑。"""
    from po_jepa.wms import encode as we
    from po_jepa.wms import training
    built = {"name": "vjepa21", "checkpoint_sha256": "a"}
    registered = {}
    monkeypatch.setattr(pl, "import_upstream", lambda root: None)
    monkeypatch.setattr(pl, "make_env", lambda env: None)
    monkeypatch.setattr(training, "load_for_planning", lambda arm, d, dev: (object(), {
        "arm": arm, "env": "wall", "seed": 1703, "encoder_identity": registered.get("x")}))
    monkeypatch.setattr(we, "build_row_encoder", lambda *a, **k: we.RowEncoder("vjepa21", False, dict(built), None))
    ran = []
    monkeypatch.setattr(pl, "run", lambda *a, **k: ran.append(k["identity"]))
    argv = ["--env", "wall", "--row", "lf", "--out", str(tmp_path), "--jepa-wms-root", str(tmp_path),
            "--run-dir", str(tmp_path), "--device", "cpu"]
    for reg in (None, {}, {**built, "name": "vjepa2"}):
        registered["x"] = reg
        with pytest.raises(SystemExit):
            pl.main(argv)
    assert ran == []
    registered["x"] = dict(built)
    assert pl.main(argv) == 0
    assert ran[0]["encoder"] == built and ran[0]["train_seed"] == 1703


def test_pusht_task_digests_must_be_sha(tmp_path):
    """Codex WMS-c1-fix2 F1：Push-T 任务身份里的摘要是 true、1、列表都不收，哪怕所有运行都一样。"""
    for bad in (True, 1, ["bad"]):
        root = tmp_path/str(bad)
        task = {**pl.pusht_task("a"*64, ["T"], "all-T"), "draws_sha256": bad}
        ok = lambda e: {"success": True, "position_diff": 1.0, "angle_diff": 0.1, "plan_model_units": [[0.0]]}  # noqa: E731
        _write_run(root/"pusht"/"random", "pusht", "random", ok, task=task)
        _write_run(root/"pusht"/"lf"/"seed1703"/"ln_l2", "pusht", "lf", ok, seed=1703, task=task)
        with pytest.raises(ValueError, match="Push-T"):
            pr.collect(root, "pusht")


def test_read_run_requires_binary_success(tmp_path):
    """Codex WMS-c1-fix2 F2：success 必须是 true/false；0.75 这类分数不能当成二值观测进比较。位置差必须是有限非负数。"""
    for bad in ({"success": 0.75}, {"success": 1}, {"success": None}, {"position_diff": math.nan},
                {"position_diff": -1.0}, {"position_diff": True}):
        d = tmp_path/str(len(list(tmp_path.iterdir())))
        _write_run(d, "wall", "random", lambda e: {"success": True, "position_diff": 1.0, **bad})
        with pytest.raises(ValueError):
            pl.read_run(d)
    d = tmp_path/"pusht"
    _write_run(d, "pusht", "random", lambda e: {"success": False, "position_diff": 1.0})
    with pytest.raises(ValueError, match="angle_diff"):
        pl.read_run(d)


def test_mechanism_and_swap_contrasts_pair_by_seed_id():
    """Codex WMS-c1-fix2 F3：机制读数和换动作误差的臂间对比也按种子编号对齐。"""
    a = {1703: np.full(96, 0.2), 1705: np.full(96, 0.5)}
    b = {1704: np.full(96, 0.1), 1705: np.full(96, 0.4)}
    stat = pr.seed_contrast(a, b, resamples=200)
    assert stat["per_seed_ids"] == [1705] and stat["per_seed"] == pytest.approx([0.1])
    import inspect
    src = inspect.getsource(pr.env_report)
    assert src.count("seed_contrast(") == 2 and "paired_bootstrap(stack(vals" not in src

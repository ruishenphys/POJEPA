"""WMS-c：CEM 规划、回合表、代价、上游环境接入、汇总判定（docs/segments/WMS-c.md）。

上游金标准（CEMPlanner、ReprTargetDistMPCObjective、sample_traj_segment_from_dset、compute_task_distribution）和
真环境（Wall、Push-T）的测试需要 jepa-wms @ 13cf1d9 的 checkout：环境变量 WMS_JEPA_WMS_ROOT 指向它，没有就跳过。
"""

from __future__ import annotations

import ast
import json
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

    def model(raw, controls, duration, grid):
        s = controls.u_values.reshape(raw.shape[0], -1)
        return raw + torch.tanh(s @ torch.ones(s.shape[1], raw.shape[-1])/10)[:, None]
    z0, zg = torch.randn(256, 8), torch.randn(256, 8)
    u = torch.randn(17, 6, 10)
    a = pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=4, tag="t")(u)
    b = pl.make_cost_fn(model, z0, zg, spec, kind="ln_l2", chunk=100, tag="t")(u)
    assert a.shape == (17,) and torch.allclose(a, b)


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

def test_run_resume_and_identity_guard(tmp_path):
    env = ev.get("wall")

    class FakeEnv:
        def __init__(self): self.calls = 0
    calls = []
    orig_setup, orig_run = pl.setup_episode, pl.run_episode
    try:
        pl.setup_episode = lambda h, e, ep, **k: ep
        pl.run_episode = lambda h, e, ep, s, **k: calls.append(ep.index) or {"schema": pl.SCHEMA, "env": "wall", "row": "zero",
                                                                          "episode": ep.index, "ep_seed": ep.seed, "success": True,
                                                                          "position_diff": 0.0}
        table = pl.episode_table()
        pl.run(env, row="zero", episodes=table[:50], env_handle=FakeEnv(), out_dir=tmp_path, identity={"row": "zero"})
        pl.run(env, row="zero", episodes=table, env_handle=FakeEnv(), out_dir=tmp_path, identity={"row": "zero"})
        assert calls == list(range(96))
        assert len(pl.read_run(tmp_path)["episodes"]) == 96
        with pytest.raises(SystemExit):
            pl.run(env, row="zero", episodes=table, env_handle=FakeEnv(), out_dir=tmp_path, identity={"row": "other"})
    finally:
        pl.setup_episode, pl.run_episode = orig_setup, orig_run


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


def test_summarize_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    table = pl.episode_table()
    blind_plans = {e.index: [[float(e.index), 0.5]] for e in table}

    def write(path, row, p, actions="own", plans=None):
        arm = row in pl.ARMS
        path.mkdir(parents=True)
        (path/"episodes").mkdir()
        (path/"run.json").write_text(json.dumps({"env": "wall", "row": row, "cost": "ln_l2" if arm else None,
                                                 "actions": actions if arm else None}))
        for e in table:
            real = 1.0 + rng.random()
            (path/"episodes"/f"ep{e.index:03d}.json").write_text(json.dumps(
                {"env": "wall", "row": row, "episode": e.index, "ep_seed": e.seed, "success": bool(rng.random() < p),
                 "position_diff": 1.0, "plan_model_units": (plans or {}).get(e.index, [[rng.random()]]),
                 **({} if not arm else
                    {**{blk: {k: {"predicted_to_reached": err + rng.random()} for k in pl.COSTS}
                        for blk in ("mechanism", "common_action")},
                     "action_swap": {k: {"error": real*share, "real_diff": real, "pred_diff": real*(1 - share)}
                                     for k in pl.COSTS}})}))
    err = share = 0.0
    for s in range(3):
        err, share = 0.0, 0.25                                               # lf：换动作相对误差 0.25
        write(tmp_path/"wall"/"lf"/f"seed{s}"/"ln_l2", "lf", .9)
        write(tmp_path/"wall"/"lf"/f"seed{s}"/"ln_l2-actzero", "lf", .05, "zero",
              blind_plans if s != 2 else None)                               # 种子 2 的干预计划和 blind 对不上
        err, share = 1.0, 1.0                                                # 基线：不看动作，相对误差 1
        if s != 1:                                                            # tf 的种子 1 训练失败：按编号配对用 0、2
            write(tmp_path/"wall"/"tf"/f"seed{s}"/"ln_l2", "tf", .3)
        write(tmp_path/"wall"/"jepa_wm"/f"seed{s}"/"ln_l2", "jepa_wm", .3)
    write(tmp_path/"wall"/"random", "random", .05)
    write(tmp_path/"wall"/"blind", "blind", .4, plans=blind_plans)
    rep = pr.summarize(tmp_path, envs=("wall",))
    w = rep["envs"]["wall"]
    assert rep["family_size"] == 2 and w["informative"]
    assert len(w["contrasts"]["lf-tf"]["per_seed"]) == 2 and len(w["contrasts"]["lf-jepa_wm"]["per_seed"]) == 3
    assert all(c["outcome"] == "win" for c in w["contrasts"].values())
    assert rep["verdict"] == "undetermined"                                  # 只有一个有信息的环境
    m = w["mechanism"]
    assert m["common_action/ln_l2/lf-tf"]["ci95"][1] < 0 and m["mechanism/ln_l1/lf-jepa_wm"]["ci95"][1] < 0
    act = w["actions"]
    lf_rate, blind_rate = w["table"]["lf"]["success"], w["table"]["blind"]["success"]
    assert act["vs_blind"]["lf"]["D"] == pytest.approx(lf_rate - blind_rate) and act["vs_blind"]["lf"]["ci95"][0] > 0
    assert act["blind_vs_random"]["D"] == pytest.approx(blind_rate - w["table"]["random"]["success"]) and blind_rate > 0.25
    assert act["disabled_equals_blind"] == {"lf": {0: True, 1: True, 2: False}}
    assert act["swap"]["ln_l2/lf"]["relative_error"]["R"] == pytest.approx(0.25)
    assert act["swap"]["ln_l2/lf"]["response_ratio"]["R"] == pytest.approx(0.75)
    assert act["swap"]["ln_l1/tf"]["relative_error"]["R"] == pytest.approx(1.0)
    assert act["swap"]["ln_l2/lf-tf"]["ci95"][1] < 0 and act["swap"]["ln_l2/lf-jepa_wm"]["D"] < 0
    assert w["table"]["blind"]["seeds"] == 1
    # 目录名和 run.json 记的 actions 对不上就拒收（干预结果不能混进主表）
    bad = tmp_path/"wall"/"tf"/"seed0"/"ln_l2"/"run.json"
    bad.write_text(json.dumps({"env": "wall", "row": "tf", "cost": "ln_l2", "actions": "zero"}))
    with pytest.raises(ValueError):
        pr.summarize(tmp_path, envs=("wall",))


def test_ratio_bootstrap():
    r = pr.ratio_bootstrap(np.array([[1., 2., 3.], [3., 2., 1.]]), np.array([4., 4., 4.]))
    assert r["R"] == pytest.approx(0.5) and r["ci95"] == pytest.approx([0.5, 0.5])
    g = np.random.default_rng(0)
    den = g.random(96) + 0.5
    r = pr.ratio_bootstrap(den*0.3 + g.normal(0, .02, 96), den)
    assert r["ci95"][0] < 0.3 < r["ci95"][1] and r["ci95"][1] - r["ci95"][0] < 0.05
    # 总量之比，不是逐回合比值的平均：分母接近 0 的回合不能主导
    assert pr.ratio_bootstrap(np.array([1., 1., 1e-6]), np.array([2., 2., 1e-9]))["R"] == pytest.approx(0.5, rel=1e-5)
    with pytest.raises(ValueError):
        pr.ratio_bootstrap(np.ones(5), np.zeros(5))

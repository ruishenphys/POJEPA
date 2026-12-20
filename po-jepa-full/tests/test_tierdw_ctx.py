"""TIERDW-CTX（2026-12-20）：按档放大的 DINO-WM（dino_wm_small）和 JEPA-WM（A6）同样读场景上下文。

规则和 CTX32 的 JEPA-WM 相同（docs/segments/TIERDW.md 的“上下文接法”一节）：
- xi：上下文编码器推断 ξ，经无偏置线性层 Linear_ξ（ξ 维 → 视觉宽）加在每帧每个 patch 的视觉嵌入上（拼动作通道之前）；
- xi-history：同上，另外推断从起点前 2 帧真实历史 + 起点帧开始滚；
- history：不建上下文编码器，只改推断的起点。
参数匹配计数含上下文编码器和 ξ 嵌入（PO 那边也含）。
"""
import copy

import pytest
import torch
from torch.nn import functional as F

from po_jepa import ac_baseline, scene_context as sc
from po_jepa.runtime import ac_training, checks

from test_ctx32_registered_context import (FORMAL, M1, WM_E, WM_GRID, WM_SCENE, _manual_history, _run_py, _wm_obs,  # noqa: F401
                                           active, make_controls, times)
from test_cnorm_switches import tree  # noqa: F401  (fixture)
from test_tierb_tier_baselines import BASE, formal, lf_cal, v20000  # noqa: F401  (fixtures)

DW = "dino_wm_small"
DINO = ac_baseline.feature_spec(width=64, heads=4, depth=2, mlp_hidden=96)


def _dw(scene=None, history=False, seed=1703):
    torch.manual_seed(seed)
    spec = ac_baseline.dataclass_replace(DINO, encoder_dim=WM_E)
    return ac_baseline.ACPredictor(spec, **({} if scene is None else dict(scene=scene)), **(dict(history=True) if history else {}))


def test_dino_wm_scene_is_built_after_the_core_and_off_is_unchanged():
    off, on = _dw(), _dw(WM_SCENE)
    assert off.scene_spec is None and off.scene_encoder is None and off.scene_embed is None
    assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items())        # 原有参数初值逐位相同
    extra = set(on.state_dict())-set(off.state_dict())
    assert extra == {"scene_encoder.project.weight", "scene_encoder.project.bias", "scene_encoder.transition.weight",
                     "scene_encoder.transition.bias", "scene_encoder.head.weight", "scene_encoder.head.bias", "scene_embed.weight"}
    assert on.scene_embed.weight.shape == (64, 8)                                              # ξ 维 → 视觉宽（不是拼接后的 74）
    assert {k: v.shape for k, v in on.scene_encoder.state_dict().items()} == \
        {k: v.shape for k, v in sc.SceneEncoder(WM_E, 2, dim=8, width=16, hidden=32).state_dict().items()}
    for bad in (dict(WM_SCENE, time="on"), dict(WM_SCENE, frames=16)):
        with pytest.raises(ValueError, match="scene context"):
            _dw(bad)


def test_dino_wm_core_adds_xi_to_the_visual_embedding_before_the_action_channels():
    model = _dw(WM_SCENE).eval()
    core = model.core
    g = torch.Generator().manual_seed(2)
    context, actions = torch.randn(2, 3, 256, WM_E, generator=g), torch.rand(2, 3, 2, generator=g)-.5
    s = torch.randn(2, 64, generator=g)
    with torch.no_grad():
        got = core.predict(context, actions, 16, 16, s)
        # 手写：视觉嵌入 + s，再拼动作通道、加 sincos、块因果 transformer、去掉动作通道、投影
        from po_jepa import wm_baselines
        x = core.predictor_embed(context)+s[:, None, None]
        a = core.action_encoder(actions)[:, :, None].expand(2, 3, 256, 10)
        x = torch.cat([x, a], 3).flatten(1, 2)+wm_baselines.sincos_3d(3, 16, 16, 74).to(x)[None]
        x = core.transformer(x, wm_baselines.block_causal_mask(3, 256, x.device)).view(2, 3, 256, 74)[..., :64]
        manual = core.predictor_proj(x)
        plain = core.predict(context, actions, 16, 16)
    assert torch.equal(got, manual) and not torch.allclose(got, plain)
    with pytest.raises(ValueError, match=r"\[B, width\]"):
        core.predict(context, actions, 16, 16, torch.zeros(2, 74))


def test_dino_wm_forward_reads_the_context_and_carries_xi():
    model = _dw(WM_SCENE).eval()
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(2, 256, WM_E, generator=g)
    controls = make_controls([2., 2.])
    with pytest.raises(ValueError, match="carries no context"):
        model(raw, controls, times(2., 2.), WM_GRID)
    value = _wm_obs(2)
    with torch.no_grad():
        out = model(sc.attach(raw.clone(), value), controls, times(2., 2.), WM_GRID)
        xi = model.scene_vector(sc.attach(raw.clone(), value))
        other = model(sc.attach(raw.clone(), _wm_obs(2, seed=9)), controls, times(2., 2.), WM_GRID)
        z0 = F.layer_norm(raw, (WM_E,))
        manual = model.rollout(z0, ac_baseline.tick_actions(controls, 2).to(raw), 16, 16, scene=xi)[:, 1]
    assert not torch.allclose(out, other) and torch.equal(out, manual)
    assert torch.equal(getattr(out, ac_baseline.AC_SCENE_ATTRIBUTE)[0], xi)


def test_dino_wm_training_loss_uses_the_clip_start_context(monkeypatch):
    model = _dw(WM_SCENE)
    g = torch.Generator().manual_seed(1)
    clips, actions = torch.randn(2, 4, 256, WM_E, generator=g), torch.rand(2, 3, 2, generator=g)-.5
    value = _wm_obs(2)
    monkeypatch.setattr(checks, "model_seed", lambda: 1703)
    with pytest.raises(ValueError, match="exactly when"):
        ac_training._wm_losses(DW, model, clips, actions, 0)
    loss, parts = ac_training._wm_losses(DW, model, clips, actions, 0, value)
    loss.backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in (*model.scene_encoder.parameters(), model.scene_embed.weight))
    with torch.no_grad():
        xi = model.scene_encoder(clips[:, 0], value)
        h = F.layer_norm(clips, (WM_E,))
        tf = F.mse_loss(model.predict_frames(h[:, :-1], actions, 16, 16, scene=xi), h[:, 1:])
    assert parts["ac_teacher_forcing"] == pytest.approx(float(tf), rel=1e-6)
    assert float(loss) == pytest.approx(float(tf)/2, rel=1e-6)                                 # DINO-WM 只做 teacher forcing


@pytest.mark.parametrize("scene", (None, WM_SCENE))
def test_dino_wm_history_start_reads_the_last_two_context_frames(scene):
    model, plain = _dw(scene, history=True).eval(), _dw(scene).eval()
    assert model.history and set(model.state_dict()) == set(plain.state_dict())
    assert all(torch.equal(v, plain.state_dict()[k]) for k, v in model.state_dict().items())   # 不加参数、初值相同
    g = torch.Generator().manual_seed(4)
    raw = torch.randn(2, 256, WM_E, generator=g)
    controls = make_controls([4., 4.])
    value = _wm_obs(2)
    with torch.no_grad():
        out = model(sc.attach(raw.clone(), value), controls, times(4., 4.), WM_GRID)
        xi = model.scene_vector(sc.attach(raw.clone(), value))
        manual = _manual_history(model, raw, value, controls, 4, xi)[:, 3]
        base = plain(sc.attach(raw.clone(), value), controls, times(4., 4.), WM_GRID)
        early = copy.deepcopy(value); early.frames[:, :-2] += 1.; early.actions[:, :-2] += .1
        same = model(sc.attach(raw.clone(), early), controls, times(4., 4.), WM_GRID)
    assert torch.equal(out, manual) and not torch.allclose(out, base)
    if scene is None:
        assert torch.equal(out, same)                                                          # 只读最后 2 帧
    holes = copy.deepcopy(value); holes.valid[:, -1] = False
    with pytest.raises(ValueError, match="real frames"):
        model(sc.attach(raw.clone(), holes), controls, times(4., 4.), WM_GRID)


@pytest.mark.parametrize("scale", ("1m", "3m"))
def test_tier_dino_wm_parameter_match_counts_the_scene_modules(lf_cal, monkeypatch, active, scale):   # noqa: F811
    """正式根 + --scene-context 32：DINO-WM 的参数数含上下文编码器和 ξ 嵌入，和同样带上下文的 PO 仍在 1% 以内；建出来的模型读上下文。"""
    from po_jepa.runtime import comparison, workflow
    monkeypatch.delenv(comparison.WM_CONTEXT_ENV, raising=False)
    formal(monkeypatch, scale)
    plain = comparison.choose_dino_wm()
    assert comparison.ac_scene(DW) is None and comparison.wm_context(DW) is None
    active(M1)
    monkeypatch.setenv(checks.SCENE_CONTEXT_ENV, "32")
    if not checks.v7_calibration_path().exists():
        workflow.write_v7_calibration(dict(sigma_z=BASE["sigma_z"], time_weight=0., space_weight=BASE["space_weight"], rho=1.0), "test")
    scene = comparison.ac_scene(DW)
    assert scene == dict(frames=32, time="off", dim=8, width=16, hidden=32) == comparison.ac_scene("jepa_wm_small")
    chosen = comparison.choose_dino_wm()
    encoder = sum(p.numel() for p in sc.SceneEncoder(1408, 2, dim=8, width=16, hidden=32).parameters())
    width = chosen["selected"]["width"]
    by_hidden = {r["mlp_hidden"]: r["parameters"] for r in plain["candidates"]}
    assert all(r["parameters"] == by_hidden[r["mlp_hidden"]]+encoder+8*width for r in chosen["candidates"])
    assert chosen["matched"] and abs(chosen["transformer_parameters"]-chosen["po_parameters"])*100 <= chosen["po_parameters"]
    model, info = ac_training.build(DW, torch.device("cpu"))
    assert model.scene_spec == scene and info["scene"] == scene and info["wm_context"] == "xi"
    assert info["parameters"] == chosen["transformer_parameters"]
    for mode in comparison.WM_CONTEXTS:
        monkeypatch.setenv(comparison.WM_CONTEXT_ENV, mode)
        assert comparison.wm_context(DW) == mode and comparison.ac_history(DW) == (mode != "xi")
        assert (comparison.ac_scene(DW) is None) == (mode == "history")
    monkeypatch.setenv(comparison.WM_CONTEXT_ENV, "xi-history")
    model, info = ac_training.build(DW, torch.device("cpu"))
    assert model.history and model.scene_spec == scene and info["wm_context"] == "xi-history"
    monkeypatch.setenv(checks.TIME_INPUT_ENV, "on")
    with pytest.raises(ValueError, match="不接显式时间输入"):
        comparison.ac_scene(DW)
    monkeypatch.delenv(comparison.WM_CONTEXT_ENV, raising=False)


def test_run_py_wm_context_takes_dino_wm(monkeypatch, tmp_path):
    monkeypatch.delenv("PO_JEPA_WM_CONTEXT", raising=False)
    code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", DW, *FORMAL, "--scene-context", "32", "--wm-context", "history")
    assert code == 0 and seen[-1]["PO_JEPA_WM_CONTEXT"] == "history"
    with pytest.raises(SystemExit):                                     # 场景上下文关着照旧拒绝
        _run_py(monkeypatch, tmp_path, "run", "--condition", DW, *FORMAL, "--wm-context", "history")
    monkeypatch.delenv("PO_JEPA_WM_CONTEXT", raising=False)

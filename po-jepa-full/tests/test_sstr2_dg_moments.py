"""SSTR2（2026-12-15，docs/segments/SSTR2.md）：空间结构开关的第三个部件 dg——粗支输入除了 2×2 块平均再带块内一阶矩。

    m_x = 右列减左列的一半、m_y = 下行减上行的一半（geometry.block_moments；一个块 a[r,c] = mean + s_x m_x + s_y m_y + s_x s_y h）
    X_0 = P_in(mean) + (m_x W_inᵀ) Λ_x + (m_y W_inᵀ) Λ_y，Λ ∈ R^{d×d} 零初始化（moment_gain [2,d,d]，建在最后）；TF 臂同样接（宽×宽）。

关时：变体 dict、协议、模型参数、前向都和以前逐位相同；开着但 Λ = 0 时前向也逐位不变。
"""
import math

import pytest
import torch

from po_jepa import losses
from po_jepa.baselines import TokenTransformer, TransformerSpec
from po_jepa.geometry import (apply_spatial_transfer, block_moments, build_spatial_transfer, carries_block_moments,
                              regular_grid)
from po_jepa.runtime import checks, comparison, evaluation, training

import test_inv_readout_inverse as inv
from test_inv_readout_inverse import GRID, TOOLS, durations, load_module, make_controls, make_z
from test_scale import SMALL_PAINTER, make_wide, perturb_wide
from test_cnorm_switches import LADDER, MAIN, _run_py, tree, write_cal  # noqa: F401  (fixture)
from test_sstr_space_structure import one_thread, wide_e  # noqa: F401  (fixtures)


def field(b=2, h=8, w=8, c=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, h*w, c, generator=g, dtype=torch.float64)


def naive_moments(values, h, w):
    """逐块循环按定义重算 (mean, m_x, m_y, h)。"""
    b, _, c = values.shape
    out = torch.zeros(4, b, (h//2)*(w//2), c, dtype=values.dtype)
    for i in range(h//2):
        for j in range(w//2):
            a = [[values[:, (2*i+r)*w+2*j+cc] for cc in range(2)] for r in range(2)]
            k = i*(w//2)+j
            out[0, :, k] = (a[0][0]+a[0][1]+a[1][0]+a[1][1])/4
            out[1, :, k] = ((a[0][1]+a[1][1])-(a[0][0]+a[1][0]))/4
            out[2, :, k] = ((a[1][0]+a[1][1])-(a[0][0]+a[0][1]))/4
            out[3, :, k] = (a[0][0]-a[0][1]-a[1][0]+a[1][1])/4
    return out


# ---------- 1. 块内一阶矩 ----------

def test_block_moments_match_the_definition_and_reconstruct_the_block():
    for h, w in ((8, 8), (16, 16), (8, 4)):
        z = field(h=h, w=w, seed=h+w)
        transfer = build_spatial_transfer(regular_grid(h, w), target_height=h//2, target_width=w//2)
        assert carries_block_moments(transfer)
        got = block_moments(z, transfer)
        ref = naive_moments(z, h, w)
        assert got.shape == (z.shape[0], 2, (h//2)*(w//2), z.shape[-1])
        assert torch.allclose(got[:, 0], ref[1], atol=1e-14) and torch.allclose(got[:, 1], ref[2], atol=1e-14)
        assert torch.allclose(apply_spatial_transfer(z, transfer), ref[0], atol=1e-14)
        # 四个值 = mean + s_x m_x + s_y m_y + s_x s_y h（第一列/行 s = −1）
        for r in range(2):
            for c in range(2):
                sx, sy = 2*c-1, 2*r-1
                rebuilt = ref[0]+sx*got[:, 0]+sy*got[:, 1]+sx*sy*ref[3]
                rows = torch.arange(h//2).repeat_interleave(w//2)*2+r
                cols = torch.arange(w//2).repeat(h//2)*2+c
                assert torch.allclose(rebuilt, z[:, rows*w+cols], atol=1e-13)


def test_block_moments_only_for_the_two_by_two_pool():
    g16 = regular_grid(16, 16)
    for size in (4, 12, 16):
        transfer = build_spatial_transfer(g16, target_height=size, target_width=size)
        assert not carries_block_moments(transfer)
        with pytest.raises(ValueError, match="2x2 block average"):
            block_moments(field(h=16, w=16), transfer)
    transfer = build_spatial_transfer(g16, target_height=8, target_width=8)
    with pytest.raises(ValueError, match="N mismatch"):
        block_moments(field(h=8, w=8), transfer)
    z = field(h=16, w=16).requires_grad_()
    block_moments(z, transfer).sum().backward()                                              # 保留梯度
    assert z.grad is not None and torch.allclose(z.grad.sum(), torch.tensor(0., dtype=torch.float64))


def test_probe_tool_uses_the_same_moments():
    tool = load_module(TOOLS/"dg_position_probe.py", "dg_position_probe")
    z = field(b=3, h=16, w=16, c=4, seed=9)
    transfer = build_spatial_transfer(regular_grid(16, 16), target_height=8, target_width=8)
    mean, m_x, m_y = tool.block_moments(z.numpy().reshape(3, 16, 16, 4))
    got = block_moments(z, transfer)
    assert torch.allclose(torch.from_numpy(mean.reshape(3, 64, 4)), apply_spatial_transfer(z, transfer), atol=1e-14)
    assert torch.allclose(torch.from_numpy(m_x.reshape(3, 64, 4)), got[:, 0], atol=1e-14)
    assert torch.allclose(torch.from_numpy(m_y.reshape(3, 64, 4)), got[:, 1], atol=1e-14)


# ---------- 2. 主结构的读入 ----------

def _paired():
    """同一组参数的两个 BE 小模型（d = 128，E = 160），开着的多一个 moment_gain。"""
    off = perturb_wide(make_wide()).eval()
    on = make_wide(painter=dict(SMALL_PAINTER, coarse_moments="dipole")).eval()
    state = dict(off.state_dict(), **{"moment_reader.gain": torch.zeros(2, on.dynamic_dim, on.dynamic_dim)})
    on.load_state_dict(state, strict=True)
    return off, on


def _coarse(seed=3):
    z16 = make_z(2, h=16, seed=seed)
    transfer = build_spatial_transfer(regular_grid(16, 16), target_height=8, target_width=8)
    return z16, transfer, apply_spatial_transfer(z16, transfer), block_moments(z16, transfer)


def test_switch_off_and_zero_gain_are_bitwise_unchanged(wide_e, one_thread):
    off, on = _paired()
    names = [n for n, _ in on.named_parameters()]
    assert names[-1] == "moment_reader.gain" and names[:-1] == [n for n, _ in off.named_parameters()]
    assert on.moment_gain.shape == (2, 128, 128) and off.moment_gain is None and off.coarse_moments == "off"
    training._parameters(on)                                                                 # 参数名单收 moment_gain
    torch.manual_seed(1703)
    fresh = make_wide(painter=dict(SMALL_PAINTER, coarse_moments="dipole"))
    torch.manual_seed(1703)
    plain = make_wide()
    for (n, a), (_, b) in zip(fresh.named_parameters(), plain.named_parameters()):
        assert torch.equal(a, b), n                                                          # 前面各参数初值不变
    assert torch.count_nonzero(fresh.moment_gain) == 0
    controls, duration = make_controls([1., 2.], seed=1), durations(1., 2.)
    z16, transfer, z8, moments = _coarse()
    with torch.no_grad():
        assert torch.equal(on(z16, controls, duration, transfer.source), off(z16, controls, duration, transfer.source))
        reference = off(z8, controls, duration, transfer.target)
        assert torch.equal(on(z8, controls, duration, transfer.target), reference)
        assert torch.equal(on(z8, controls, duration, transfer.target, moments=moments), reference)   # Λ = 0
    with pytest.raises(ValueError, match="coarse_moments on"):
        off(z8, controls, duration, transfer.target, moments=moments)
    with pytest.raises(ValueError, match="coarse_moments must be one of"):
        make_wide(painter=dict(SMALL_PAINTER, coarse_moments="quadrupole"))


def test_read_in_matches_the_formula_and_zero_duration_is_identity(wide_e, one_thread):
    _, on = _paired()
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        on.moment_gain.copy_(torch.randn(on.moment_gain.shape, generator=g)*.05)
    z16, transfer, z8, moments = _coarse()
    with torch.no_grad():
        query = on.prepare_query(z8, transfer.target, moments=moments)
        plain = on.prepare_query(z8, transfer.target)
        w_in = on.projection_weights()[0].double()
        expected = plain.projected.double()+sum((moments[:, k].double()@w_in.T)@on.moment_gain[k].double() for k in range(2))
        assert torch.allclose(query.projected.double(), expected, rtol=1e-5, atol=1e-5)
        # Λ_x 只吃 m_x：交换两片矩，结果变
        swapped = on.prepare_query(z8, transfer.target, moments=moments.flip(1))
        assert not torch.allclose(swapped.projected, query.projected)
        controls = make_controls([1., 2.], seed=1)
        moved = on(z8, controls, durations(1., 2.), transfer.target, moments=moments)
        assert not torch.equal(moved, on(z8, controls, durations(1., 2.), transfer.target))
        assert torch.isfinite(moved).all()
        # 残差读出：零时长 = 起点（矩只进 X_0，读出的 W_out(Y_0) − W_out(Y_0) 抵消）
        still = on(z8, make_controls([1., 1.], seed=1), durations(0., 0.), transfer.target, moments=moments)
        assert torch.equal(still, z8)
    for bad in (moments[:, :1], moments.double(), moments[:1], moments*float("nan")):
        with pytest.raises(ValueError, match="moments must"):
            on(z8, controls, durations(1., 2.), transfer.target, moments=bad)


def test_snapshot_carries_the_key_only_when_on(wide_e):
    off, on = _paired()
    assert training._model_config(on)["projection"]["painter"]["coarse_moments"] == "dipole"
    assert "coarse_moments" not in training._model_config(off)["projection"]["painter"]


# ---------- 3. 粗化入口：训练空间项、多分辨率项 ----------

def test_coarse_input_routes_moments_only_where_they_exist(wide_e):
    off, on = _paired()
    z16, transfer, z8, moments = _coarse()
    coarse_z, extra = losses.coarse_input(on, z16, transfer)
    assert torch.equal(coarse_z, z8) and torch.equal(extra["moments"], moments)
    assert losses.coarse_input(on, z16, transfer, moments=False)[1] == {}
    assert losses.coarse_input(off, z16, transfer)[1] == {}
    bilinear = build_spatial_transfer(regular_grid(16, 16), target_height=12, target_width=12)
    assert losses.coarse_input(on, z16, bilinear)[1] == {}


def test_spatial_and_multires_predictions_use_the_moments(wide_e, one_thread):
    _, on = _paired()
    with torch.no_grad():
        on.moment_gain.normal_(0., .05, generator=torch.Generator().manual_seed(2))
    z16, transfer, z8, moments = _coarse()
    controls, duration = make_controls([1., 2.], seed=1), durations(1., 2.)
    with torch.no_grad():
        with_moments = on(z8, controls, duration, transfer.target, moments=moments)
        p = losses.spatial_predictions(on, z16, controls, duration, transfer)
        q = losses.spatial_predictions(on, z16, controls, duration, transfer, moments=False)
        assert torch.equal(p.coarse_prediction, with_moments)
        assert torch.equal(q.coarse_prediction, on(z8, controls, duration, transfer.target))
        assert torch.equal(p.restricted_prediction, q.restricted_prediction)
        assert torch.equal(losses.multires_prediction(on, z16, controls, duration, transfer), with_moments)
        # 尺度不变项的起点仍是 RZ
        r = losses.spatial_predictions(on, z16, controls, duration, transfer, raw_target=z16*1.1)
        assert torch.equal(r.coarse_start, z8)


def test_training_step_reaches_the_gain(wide_e, one_thread):
    _, on = _paired()
    on.train()
    optimizer = training.make_optimizer(on)
    batch = inv.make_batch([1., 2., 4., 8.])
    assert carries_block_moments(batch.transfer)
    result = training.train_step(on, optimizer, batch, loss_config=inv.config(), completed_steps=0, condition="full")
    assert all(math.isfinite(float(v)) for v in result.loss_values.values())
    assert torch.count_nonzero(on.moment_gain) > 0                                           # 空间项的梯度到了 Λ


# ---------- 4. TF 臂 ----------

def test_transformer_moment_read_in():
    torch.manual_seed(1703)
    plain = TokenTransformer(TransformerSpec(encoder_dim=inv.E, residual=True))
    torch.manual_seed(1703)
    tf = TokenTransformer(TransformerSpec(encoder_dim=inv.E, residual=True), coarse_moments="dipole")
    names = [n for n, _ in tf.named_parameters()]
    assert names[-1] == "moment_reader.gain" and names[:-1] == [n for n, _ in plain.named_parameters()]
    assert tf.moment_gain.shape == (2, 64, 64) and torch.count_nonzero(tf.moment_gain) == 0
    for (n, a), (_, b) in zip(tf.named_parameters(), plain.named_parameters()):
        assert torch.equal(a, b), n
    with torch.no_grad():
        tf.p_out.weight.normal_(0., .02, generator=torch.Generator().manual_seed(1))
        plain.p_out.weight.copy_(tf.p_out.weight)
    tf.eval(), plain.eval()
    z16 = make_z(2, h=16, seed=4)
    transfer = build_spatial_transfer(regular_grid(16, 16), target_height=8, target_width=8)
    z8, moments = apply_spatial_transfer(z16, transfer), block_moments(z16, transfer)
    controls, duration = make_controls([1., 2.], seed=1), durations(1., 2.)
    with torch.no_grad():
        base = plain(z8, controls, duration, transfer.target)
        assert torch.equal(tf(z8, controls, duration, transfer.target, moments=moments), base)
        tf.moment_gain.normal_(0., .05, generator=torch.Generator().manual_seed(3))
        moved = tf(z8, controls, duration, transfer.target, moments=moments)
        assert not torch.equal(moved, base)
        assert torch.equal(losses.multires_prediction(tf, z16, controls, duration, transfer), moved)
        # 公式：把矩项加进 P_in 的偏置路径之外，等价于把 Σ (M_k P_inᵀ) Λ_k 加到空间 token 上
        extra = sum((moments[:, k]@tf.p_in.weight.T)@tf.moment_gain[k] for k in range(2))
        hook = plain.p_in.register_forward_hook(lambda module, args, out: out+extra)
        try:
            assert torch.allclose(plain(z8, controls, duration, transfer.target), moved, atol=1e-6)
        finally:
            hook.remove()
    with pytest.raises(ValueError, match="coarse_moments 'dipole'"):
        TokenTransformer(TransformerSpec(encoder_dim=inv.E))(z8, controls, duration, transfer.target, moments=moments)
    with pytest.raises(ValueError, match="'off' or 'dipole'"):
        TokenTransformer(TransformerSpec(encoder_dim=inv.E), coarse_moments="on")


# ---------- 5. 开关：变体、协议、条件、TF 配平 ----------

@pytest.mark.parametrize("value,suffix", [("dg", "~sdg"), ("inv-dg", "~sinvdg"), ("nyq-dg", "~snyqdg"),
                                          ("inv-nyq-dg", "~sinvnyqdg"), ("inv", "~sinv"), ("inv-nyq", "~sinvnyq")])
def test_values_suffixes_and_parts(tree, monkeypatch, value, suffix):
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, value)
    variant = checks.v7_variant()
    assert variant["space_structure"] == value and checks.space_structure_suffix(variant) == suffix
    parts = set(value.split("-"))
    assert checks.space_invariant(value) == ("inv" in parts)
    assert checks.space_nyquist(value) == ("nyq" in parts)
    assert checks.space_moments(value) == ("dg" in parts)
    assert checks.v7_calibration_path().name == f"{LADDER}{suffix}.yaml"


@pytest.mark.parametrize("scale", ["base", "1m"])
def test_protocol_model_and_matched_transformer(tree, monkeypatch, scale):
    ladder_name = LADDER+("" if scale == "base" else f"~s{scale}")
    if scale != "base":
        monkeypatch.setenv(checks.SCALE_ENV, scale)
    write_cal(tree, f"{ladder_name}.yaml")
    ladder = checks.load_protocol()
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "dg")
    write_cal(tree, f"{ladder_name}~sdg.yaml", time_weight=.2, space_weight=.3)
    protocol = checks.load_protocol()
    assert protocol["model"]["painter"]["coarse_moments"] == "dipole"
    assert "space_consistency_form" not in protocol["loss"] and "position_band" not in protocol["model"]["painter"]
    painter = {k: v for k, v in protocol["model"]["painter"].items() if k != "coarse_moments"}
    assert painter == ladder["model"].get("painter", painter)
    model = checks.build_full_model(protocol, torch.device("cpu"))
    d = model.dynamic_dim
    assert model.moment_gain.shape == (2, d, d)
    assert comparison._make_transformer(TransformerSpec(), torch.device("cpu")).moment_gain is not None
    # 参数配平：两边各多 2·d²、2·宽²，按同一条 1% 规则仍选得出 TF
    registration = comparison.choose_architecture()
    assert registration["matched"]
    selected = comparison._make_transformer(TransformerSpec(**registration["selected"]), torch.device("cpu"))
    assert comparison.parameter_counts(selected)["modules"]["moment_reader"] == 2*selected.spec.width**2
    assert comparison.parameter_counts(model)["modules"]["moment_reader"] == 2*d*d


def test_multires_arm_takes_dg_alone(tree, monkeypatch):
    monkeypatch.setenv(checks.SCALE_ENV, "1m")
    monkeypatch.setenv(checks.MULTIRES_ENV, "1")
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "dg")
    variant = checks.v7_variant()
    assert variant["space_structure"] == "dg" and variant["multires_jepa"] == "1"
    for condition in ("po_jepa_no_consistency", "matched_transformer"):
        checks.require_variant_allowed(condition)
    for value in ("inv-dg", "nyq-dg", "inv", "nyq"):
        monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, value)
        with pytest.raises(ValueError, match="does not combine"):
            checks.v7_variant()
    monkeypatch.delenv(checks.MULTIRES_ENV)
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "dg")
    checks.require_variant_allowed("matched_transformer")                                    # TIERB：档位根下不带臂也收 TF
    with pytest.raises(ValueError, match="空间一致性结构开关"):
        checks.require_variant_allowed("po_jepa_rollout_sup")                               # 不带臂时其余条件仍拒绝


def test_off_builds_no_moments(tree, monkeypatch):
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "inv-nyq")
    write_cal(tree, f"{LADDER}~sinvnyq.yaml", time_weight=.2, space_weight=.3)
    protocol = checks.load_protocol()
    assert "coarse_moments" not in protocol["model"]["painter"]
    assert checks.build_full_model(protocol, torch.device("cpu")).moment_gain is None
    assert comparison._make_transformer(TransformerSpec(), torch.device("cpu")).moment_gain is None


# ---------- 6. 评测：两种口径 ----------

def test_pair_metric_names_only_grow_under_dg(tree, monkeypatch):
    base = evaluation.metric_units("pair")
    assert set(base) == {"scd_frobenius", "scd_rms", "scd_per_second", "scd_rms_per_second", "scd_normalized"}
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "dg")
    grown = evaluation.metric_units("pair")
    assert set(grown) == set(base) | {name+"_mean_input" for name in base}
    assert all(grown[name+"_mean_input"] == unit for name, unit in base.items())
    assert evaluation.metric_units("point", 8) == evaluation.metric_units("point", 8)


class _Window:
    def __init__(self, z16, target, controls, duration):
        inputs = type("I", (), {})()
        inputs.raw_z, inputs.grid, inputs.controls, inputs.duration = z16, regular_grid(16, 16), controls, duration
        self.inputs = inputs
        self.target = type("T", (), {"raw_z": target})()


def test_pair_metrics_report_both_ways(tree, monkeypatch, wide_e, one_thread):
    monkeypatch.setenv(checks.SPACE_STRUCTURE_ENV, "dg")
    _, on = _paired()
    with torch.no_grad():
        on.moment_gain.normal_(0., .05, generator=torch.Generator().manual_seed(2))
    z16 = make_z(1, h=16, seed=3)
    controls, duration = make_controls([2.], seed=1), durations(2.)
    window = _Window(z16, z16*1.1, controls, duration)
    query = type("Q", (), {"kind": "pair", "grid_size": 8})()
    monkeypatch.setattr(evaluation, "_recipient", lambda w, q: None)
    values, extra = evaluation.pair_metrics(on, window, query)
    assert set(values) == set(evaluation.metric_units("pair"))
    transfer = build_spatial_transfer(regular_grid(16, 16), target_height=8, target_width=8)
    with torch.no_grad():
        own = losses.spatial_predictions(on, z16, controls, duration, transfer)
        mean = losses.spatial_predictions(on, z16, controls, duration, transfer, moments=False)
    from po_jepa import metrics
    for suffix, p in (("", own), ("_mean_input", mean)):
        record = comparison.SpatialPredictions(p.restricted_prediction, p.coarse_prediction, p.difference, duration.clone(), transfer.target)
        assert values["scd_rms"+suffix] == pytest.approx(float(metrics.spatial_commutation_rms_defect(record).values.double().mean()), rel=1e-6)
    assert values["scd_rms"] != values["scd_rms_mean_input"]
    assert "coarse_scale" in extra and "coarse_scale_mean_input" in extra
    assert evaluation.coarse_kwargs(on, window, 16) == {} and evaluation.coarse_kwargs(on, window, 12) == {}
    assert torch.equal(evaluation.coarse_kwargs(on, window, 8)["moments"], block_moments(z16, transfer))


# ---------- 7. run.py、任务表、汇总标签 ----------

def test_run_py_passes_dg_and_the_arm(monkeypatch, tmp_path):
    for value in ("dg", "inv-dg", "nyq-dg", "inv-nyq-dg"):
        code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", "po_jepa_full", *MAIN, "--scale", "1m", "--space-structure", value)
        assert code == 0 and seen[-1]["PO_JEPA_SPACE_STRUCTURE"] == value
    for condition in ("matched_transformer", "po_jepa_no_consistency", "identity"):
        code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", condition, *MAIN, "--scale", "1m", "--multires-jepa", "1",
                             "--space-structure", "dg")
        assert code == 0 and seen[-1]["PO_JEPA_SPACE_STRUCTURE"] == "dg" and seen[-1]["PO_JEPA_MULTIRES_JEPA"] == "1"


    # TIERB（2026-12-16）：档位根下不带臂也收 TF、identity（同根对照和参照；以前在下面的拒绝表里）
    for condition in ("matched_transformer", "identity"):
        code, seen = _run_py(monkeypatch, tmp_path, "run", "--condition", condition, "--seed", "1703", *MAIN, "--scale", "1m",
                             "--space-structure", "dg")
        assert code == 0 and seen[-1]["PO_JEPA_SPACE_STRUCTURE"] == "dg" and seen[-1].get("PO_JEPA_MULTIRES_JEPA", "0") == "0"


@pytest.mark.parametrize("extra", [
    ("run", "--condition", "matched_transformer", "--multires-jepa", "1", "--space-structure", "inv-dg"),
    ("run", "--condition", "painter_only", "--multires-jepa", "1", "--space-structure", "dg"),
])
def test_run_py_refuses_dg(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit):
        _run_py(monkeypatch, tmp_path, *extra, *MAIN, "--scale", "1m")


def test_summary_labels_and_job_lines():
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_sstr2")
    small = load_module(TOOLS/"summarize_small_validation.py", "small_sstr2")
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_sstr2")
    variant = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
                   bounded_expansion="be", painter="on", scale="1m")
    for value, suffix, method in (("dg", "sdg", "sdg"), ("inv-nyq-dg", "sinvnyqdg", "sinvnyqdg")):
        v = dict(variant, space_structure=value)
        assert summary._variant_suffix(dict(variant=v)) == f"~dyadic~K16c~invb~be~paint~s1m~{suffix}" == checks.variant_suffix(v)
        assert small.variant_label(v) == f"dyadic-invb-K16c-be-paint-s1m-{suffix}"
        assert jobs.scale_method_root("1m", method).endswith(small.variant_label(v))
    lf = dict(variant, structure="lf", space_structure="inv-nyq-dg")
    assert jobs.scale_method_root("1m", "lf-sinvnyqdg").endswith(small.variant_label(lf))
    arm = dict(variant, space_structure="dg", multires_jepa="1")
    assert jobs.scale_multires_root("1m", moments=True).endswith(small.variant_label(arm))
    assert jobs.scale_multires_root("1m").endswith(small.variant_label(dict(variant, multires_jepa="1")))
    for method in ("sdg", "sinvnyqdg", "lf-sinvnyqdg"):
        runs = [l for l in jobs.job_lines("scale-method", scales=("1m",), method=method, scenes=("double_well",)) if l.startswith("python run.py")]
        assert sum(l.startswith("python run.py calibrate") for l in runs) == 1 and len(runs) == 2
        assert all(l.count("--space-structure") == 1 for l in runs)
    runs = [l for l in jobs.job_lines("scale-multires-dg", scales=("1m",), scenes=("double_well",)) if l.startswith("python run.py")]
    assert len(runs) == 3 and all(l.count("--space-structure dg") == 1 and "--multires-jepa 1" in l and "-sdg-mr1/" in l for l in runs)
    plain = [l for l in jobs.job_lines("scale-multires", scales=("1m",), scenes=("double_well",)) if l.startswith("python run.py")]
    assert all("--space-structure" not in l.split("--multires-jepa")[1] and "-sdg" not in l for l in plain)


def test_validation_paths_route_moments_for_the_transformer_arm(one_thread):
    """验证里 TF 分支的 SCD 和 8×8 直接预测（comparison.evaluate_batch、coarse_future）都经 coarse_input。"""
    torch.manual_seed(1703)
    tf = TokenTransformer(TransformerSpec(encoder_dim=inv.E, residual=True), coarse_moments="dipole").eval()
    with torch.no_grad():
        tf.p_out.weight.normal_(0., .02, generator=torch.Generator().manual_seed(1))
        tf.moment_gain.normal_(0., .05, generator=torch.Generator().manual_seed(3))
    z16 = make_z(2, h=16, seed=4)
    target = z16*1.1
    transfer = build_spatial_transfer(regular_grid(16, 16), target_height=8, target_width=8)
    controls, duration = make_controls([1., 2.], seed=1), durations(1., 2.)
    from po_jepa import metrics
    with torch.no_grad():
        values = comparison.evaluate_batch(tf, z16, controls, duration, transfer, target, inv.config())
        fine = apply_spatial_transfer(tf(z16, controls, duration, transfer.source), transfer)
        coarse = tf(apply_spatial_transfer(z16, transfer), controls, duration, transfer.target, moments=block_moments(z16, transfer))
        record = comparison.SpatialPredictions(fine, coarse, fine-coarse, duration.clone(), transfer.target)
        expected = metrics.spatial_commutation_defect(record)
        assert torch.equal(values[expected.name].values, expected.values)
        future = comparison.coarse_future(tf, z16, controls, duration, transfer.source, target, inv.config())
        direct = comparison.jepa_distance(coarse, apply_spatial_transfer(target, transfer), config=inv.config()).per_sample
        assert torch.equal(future["future_jepa_distance_grid8"], direct.double())


# ---------- Codex SSTR2 P1-1：没有任何矩支路的更新（无一致性、标定预训练、TF 不带多分辨率项）----------

def test_update_without_a_moment_branch_leaves_the_gain_untouched(wide_e, one_thread):
    """λ_s = 0、多分辨率项关时这一步不调读入，Λ 没有梯度：照常更新（Λ 的梯度记为 0，逐位不动、AdamW 状态照常覆盖），
    但调过读入却没拿到梯度的仍然报错。"""
    _, on = _paired()
    on.train()
    optimizer = training.make_optimizer(on)
    batch = inv.make_batch([1., 2., 4., 8.])
    before = on.moment_gain.detach().clone()
    other = {n: p.detach().clone() for n, p in on.named_parameters() if n != "moment_reader.gain"}
    result = training.train_step(on, optimizer, batch, loss_config=inv.config(time_weight=0., space_weight=0.),
                                 completed_steps=0, condition="no_consistency")
    assert all(v is None or math.isfinite(float(v)) for v in result.loss_values.values())
    assert torch.equal(on.moment_gain, before)
    assert any(not torch.equal(p, other[n]) for n, p in on.named_parameters() if n != "moment_reader.gain")
    assert set(optimizer.state) == {p for _, p in on.named_parameters()}
    # 之后带空间项的一步照常到 Λ
    training.train_step(on, optimizer, batch, loss_config=inv.config(), completed_steps=1, condition="full")
    assert torch.count_nonzero(on.moment_gain) > 0


def test_a_used_read_in_without_gradient_still_refuses(wide_e, one_thread, monkeypatch):
    _, on = _paired()
    on.train()
    optimizer = training.make_optimizer(on)
    batch = inv.make_batch([1., 2., 4., 8.])
    real = type(on.moment_reader).forward
    monkeypatch.setattr(type(on.moment_reader), "forward",
                        lambda self, m, r, w: real(self, m, r, w).detach())           # 调了读入，梯度却断了
    with pytest.raises(ValueError, match="moment_reader.gain"):
        training.train_step(on, optimizer, batch, loss_config=inv.config(), completed_steps=0, condition="full")


def test_transformer_update_without_multires_leaves_the_gain_untouched(monkeypatch):
    monkeypatch.setenv("PO_JEPA_SPACE_STRUCTURE", "dg")
    torch.manual_seed(1703)
    tf = TokenTransformer(TransformerSpec(encoder_dim=inv.E, residual=True), coarse_moments="dipole").train()
    optimizer = comparison.make_optimizer(tf)
    batch = inv.make_batch([1., 2., 4., 8.])
    config = inv.config(time_weight=0., space_weight=0.)
    result = comparison.condition_step("matched_transformer", tf, optimizer, batch, config, 0)
    assert math.isfinite(float(result.loss_values["jepa"]))
    assert torch.count_nonzero(tf.moment_gain) == 0


def test_moment_arm_summary_pairs_with_the_sdg_root(tmp_path, monkeypatch):
    """Codex SSTR2 P2-1：带矩臂的任务表把汇总的基线指到同档 --method sdg 的根；用真的汇总器在合成任务上跑出两条跨组配对。"""
    import json
    import shlex
    import sys
    from test_multires_arm import LADDER_VARIANT, errors, fake_job
    jobs = load_module(TOOLS/"make_small_validation_jobs.py", "jobs_sstr2_pairs")
    lines = jobs.job_lines("scale-multires-dg", scales=("1m",), scenes=("double_well",))
    summary_line = next(l for l in lines if l.startswith("python tools/summarize_v7.py"))
    score_line = next(l for l in lines if l.startswith(f"python {jobs.SCALE_SCORE_TOOL}"))
    argv = shlex.split(summary_line)
    arm_root, base_root = argv[argv.index("--results")+1], argv[argv.index("--baseline-results")+1]
    assert base_root == jobs.scale_method_root("1m", "sdg") and arm_root == jobs.scale_multires_root("1m", moments=True)
    assert f"--results {jobs.scale_method_root('1m', 'sdg')} --results {arm_root}" in score_line
    assert arm_root.removesuffix("-mr1") == base_root                       # summarize_ladder 去掉 -mr1 找同档根
    plain = next(l for l in jobs.job_lines("scale-multires", scales=("1m",), scenes=("double_well",))
                 if l.startswith("python tools/summarize_v7.py"))
    assert f"--baseline-results {jobs.scale_root('1m')} " in plain          # 不带矩的臂不变

    base_variant = dict(LADDER_VARIANT, space_structure="dg")
    arm_variant = dict(base_variant, multires_jepa="1")
    fake_job(tmp_path/"base", "po_jepa_full", errors(.5, .6, .3), variant=base_variant)
    for c, e in (("matched_transformer", errors(.62, .7, .4)), ("po_jepa_no_consistency", errors(.56, .65, .35))):
        fake_job(tmp_path/"arm", c, e, variant=arm_variant, registration="new")
    summary = load_module(TOOLS/"summarize_v7.py", "summarize_v7_sstr2_pairs")
    out = tmp_path/"summary"
    monkeypatch.setattr(sys, "argv", ["summarize_v7.py", "--results", str(tmp_path/"arm"), "--baseline-results",
                                      str(tmp_path/"base"), "--output", str(out)])
    summary.main()
    s = json.loads((out/"summary.json").read_text())
    across = {r["comparison"] for r in s["multires_arm"]["across_seeds"]}
    assert {"po_jepa_full − matched_transformer~mr1", "po_jepa_full − po_jepa_no_consistency~mr1"} <= across
    assert all("~sdg" in c["dataset"] for c in s["multires_arm"]["comparisons"])
    assert not any("找不到同档阶梯" in p["problem"] for p in s["problems"])


def test_probe_gate_needs_trajectory_groups(tmp_path, monkeypatch):
    """Codex SSTR2 P2-2：不给 --groups 时只出诊断数，gate_b_pass 为 null；给了就按整条轨迹切，三段轨迹不相交。"""
    import json
    import sys
    import numpy as np
    tool = load_module(TOOLS/"dg_position_probe.py", "dg_position_probe_groups")
    groups = np.repeat(np.arange(11), 5)
    parts = tool.splits(len(groups), groups)
    ids = [set(groups[p].tolist()) for p in parts]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]) and sum(map(len, parts)) == len(groups)
    framewise = tool.splits(len(groups), None)
    assert set(groups[framewise[0]].tolist()) & set(groups[framewise[1]].tolist())     # 逐帧切会把一条轨迹切开
    rng = np.random.default_rng(0)
    np.save(tmp_path/"f.npy", rng.normal(size=(len(groups), 16, 16, 6)).astype(np.float32))
    np.save(tmp_path/"s.npy", rng.normal(size=(len(groups), 2)))
    np.save(tmp_path/"g.npy", groups)
    base = ["dg_position_probe.py", "--features", str(tmp_path/"f.npy"), "--states", str(tmp_path/"s.npy"),
            "--position-columns", "0,1", "--dims", "3", "--iterations", "1"]
    for extra, name in (([], "a.json"), (["--groups", str(tmp_path/"g.npy")], "b.json")):
        monkeypatch.setattr(sys, "argv", base+extra+["--out", str(tmp_path/name)])
        tool.main()
    a, b = (json.loads((tmp_path/n).read_text()) for n in ("a.json", "b.json"))
    assert a["gate_b_pass"] is None and a["grouped_split"] is False
    assert isinstance(b["gate_b_pass"], bool) and b["grouped_split"] is True

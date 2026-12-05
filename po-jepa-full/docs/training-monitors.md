# 训练监测（MON，2026-12-05）

只记录、不改训练：开不开这三项，训练的参数、AdamW 状态和随机数逐位相同（`tests/test_training_monitors.py`，单线程下比）。
来源：headroom 分析 §4 第 3 项；Codex AUDIT1 #4（谱截断可能拆开重根）、#18（λ 标定量不等于实际贡献）；新结构排查 N7（一致性过强的读法）。
代码在 `src/po_jepa/runtime/monitors.py`，由 `runtime/comparison.py` 的 `run_prepared_condition` 调用。

**会改训练源码身份**（`comparison.py`、`training.py` 改了，`monitors.py` 进了预登记的来源列表）：只用于 c78e7c9 之后新开的训练；在跑的阶梯不 pull，旧训练目录不能用新代码续训。

## 记了什么

| 位置 | 字段 | 含义 |
|---|---|---|
| `updates/NNNN.json`（每步） | `spectral_cutoff["HxW"]` | 这一步每次完整 Φ 实际求出的谱：`modes`=K、`phi_calls`、`samples`、`min_relative_gap`、`median_relative_gap`（(λ_{K+1}−λ_K)/λ_K）、`min_absolute_gap`、`below_flag`（相对间隙 < 1e-3 的样本数）、`nonpositive_lambda_k`；K = N 时 `cutoff: null`。TF、AC 为 null |
| `updates/NNNN.json`（测量步，`monitoring.consistency_interval`） | `consistency_gradient.groups` | PO 类（full、no_consistency、time_only、space_only、fixed_fourier）按 `dynamics`、`read_in`（p_in）、`painter`、`readout`（p_out）和 `all` 分组：三项梯度范数、两两余弦、加权一致性占比 λ·w·‖g_c‖/‖g_J‖、贡献 c_k、能量占比 |
| `monitor-curves.json`（训练结束） | `loss_share`、`gradient`、`spectral_cutoff` | 逐步的损失占比（weighted_time/total、weighted_space/total）、各测量点的梯度占比和分组量、逐步的最小相对间隙 |
| `report.json` | `training_monitors` | 上面三条曲线的摘要；`consistency.too_strong`：预热后加权梯度占比中位数 > 3ρ（N7 登记的读法，只标记，不停训练） |

## 口径

- 梯度沿用 v6 的测量时机：本步更新后的参数、本步那一批，和已有的 `consistency_gradient.share` 同一次求导，没有多做前向或反向。量的是梯度，不是 AdamW 的实际更新量；裁剪是整体等比缩放，不改占比和夹角。
- 贡献 c_k = ⟨a_k g_k, e⟩/‖e‖²，e = Σ_k a_k g_k，a_J = 1，a_t = λ_t·w(s)，a_s = λ_s·w(s)。同一组内三项之和为 1，负值表示和合成方向相反。能量占比 = ‖e_组‖²/‖e‖²，各组之和为 1。分段真值监督项（β > 0）不在 e 里。
- 谱间隙只读 `SpectralResult` 里已有的 CPU float64 诊断（临时包住 `model.spectrum.spectrum_for`，原样转交），不多求谱。多段切分的重启只在部分样本上求谱，所以 `samples` 按实际行数加。
- 1e-3 和 3ρ 都是描述性门槛，不进选点、早停或任何判定。
- DROID 的训练循环（`droid/train.py`）没接这三项。

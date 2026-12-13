# LRDIV 学习率除数：给阶梯 10m、30m 的 1e-3/3 重跑

2026-12-12 · 协调者按自动推进开的执行线程 · 基于 `seg/LSTRAT-ladder-stratum-fill` 9e364a3（PR #58，汇总脚本补 stratum；它又基于 full-model 477cbcb）· 分支 `seg/LRDIV-lr-divisor`

依据：运行包 `SCALE_LADDER_RUNBOOK.md` §1b（2026-12-04 事先写定：发散或不动的训练算学习率问题，用 1e-3/3 重跑一次）；机哥 12-09、12-11 回传的 DW 阶梯里 30m 两条、10m 两条在第 2000～5000 步塌缩；段说明 `unified-plan/lr-rerun/2026-12-12_LRDIV-spec.md`（项目文件夹）。

## 1. 改了什么

开关 `run.py --lr-divisor {1,3}`（环境变量 `PO_JEPA_LR_DIVISOR`，默认 1）。

- 日程（`runtime/training.py`）：第 s 步（completed_steps，从 0 计）实际学习率
  lr_d(s) = lr_1(s) / d，lr_1(s) = 1e-3·(s+1)/W（s < W），否则 lr_min + (1e-3 − lr_min)·(1 + cos(π·min(s−W, S−W)/(S−W)))/2。
  2 万步档 W = 1000、S = 20000、lr_min = 1e-4，所以 d = 3 时峰值 3.33e-4、地板 3.33e-5，预热、衰减步数不变。实现先按原式算 lr_1(s) 再除以 d；d = 1 时直接返回原式的值。
- 优化器登记值 `training.registered_lr()` = 1e-3/d（d = 1 时就是 `BASE_LR`）。PO 的 `make_optimizer` 和 `_optimizer` 核验、同规模 TF 的 `comparison.make_optimizer`（`_tf_optimizer` 拿它核）、只有画图部分的 `painter_only.make_optimizer` 都用它，所以 PO 和 TF 同一个除数，登记值和核验值出自同一个函数。`scheduled_step` 每步把 lr 临时设成日程值、步后恢复登记值（以前也是这样，现在登记值是 1e-3/d）。梯度裁剪、AdamW 其余超参不变。
- 记录：变体 dict 多 `lr_divisor: "3"`，进 job.json、预登记（`comparison.preregister` 的 variant）；每条 `updates/*.json` 的 `learning_rate` 本来就记 `scheduled_lr`，现在是除过的值；检查点的 `optimizer_config` 记实际登记的 lr。
- 续训、评测读检查点：预登记不同（v7jobs.run_job 拒绝 “old job preregistration differs”），检查点里的 lr 也不同，两层都拦：PO 检查点的 `optimizer_config` 带 lr（`load_training_checkpoint` 报 mismatch）；TF 检查点没有单独的 `optimizer_config`，lr 在 `optimizer_state.param_groups` 里，由 `_check_optimizer_state` 在 `load_state_dict` 之前核（Codex LRDIV1 核实）。读任务目录的工具（state_ablation、readin_subspace、action_check、state_readout……）经 `plan_v7._job_env` 按 job.json 设回除数，能读 -lr3 的检查点，阶梯原来的任务照样设回 1。
- 范围：只接规模档位（`--scale`，档位本身只接主结构 K16c + 互逆 b + be）；条件只收 `po_jepa_full`、`po_jepa_no_consistency`、`matched_transformer`，run 另收不训练的 `identity`（它没有优化器，除数不起作用，但写进 job.json，主分数要求它和同根的训练变体一致）；命令只收 run、resume、evaluate、check。`calibrate`、`calibrate-addon`、`equal-step`、`painter_only` 拒绝（run.py 和子进程里 `checks.require_lr_divisor_allowed` 两处）。机器上残留的 `PO_JEPA_LR_DIVISOR` 而命令没写 `--lr-divisor` 时拒绝（以前的任务行不会被悄悄改成别的学习率）。
- 标定：标定文件名不带除数，读同档阶梯的那份（σ_z、λ_t、λ_s 不变），重跑只改学习率这一个量。calibrate 拒绝，因为标定里也有训练步，换学习率标出来的 λ 会写进同名文件。
- 命名：结果根和主分数用的标签接 `-lr3`（`summarize_small_validation.variant_label`），v7 汇总分组接 `~lr3`（`summarize_v7._variant_suffix`、`checks.lr_divisor_suffix`），都放在最后。`summarize_ladder` 靠这个标签核“变体和结果根目录名一致”，所以 `-lr3` 根自动认得；没有除数的任务放进 -lr3 根、或反过来，都不进主分数。

- DROID（LRDIV-fix1，Codex LRDIV1 P2）：DROID 用自己的条件工厂，不经 `require_variant_allowed`；进程继承一整套合法的阶梯环境（v7、主结构、档位、除数 3）时，PO、TF 两支会经共享的 `registered_lr`、`scheduled_lr` 吃到除数。现在 `droid/conditions.build` 和 `make_optimizer` 开头调 `checks.require_default_lr_divisor("DROID")`：只看 `PO_JEPA_LR_DIVISOR` 本身，不是 1 就拒绝；不设或 1 时直接返回，DROID 原路径不变。

## 2. 任务表

`python tools/make_small_validation_jobs.py --stage scale-lr --scales 30m,10m --scenes double_well`：每档 `S<档>-L2` 检查 1 条、`S<档>-L` 训练加评测 3 条（po_jepa_full、matched_transformer、identity）、`S<档>-LE` 汇总 2 条（summarize_v7 和阶梯主分数）；两档共 12 条 python 命令，其中 6 条 `run.py run` 带 `--lr-divisor 3`。每条命令和同档阶梯的那条逐字相同，只在开关后面加 `--lr-divisor 3`、结果根换成 `…-s<档>-lr3`（测试逐条核对）。不排标定（要先从阶梯的 clone 复制同档标定文件）。阶梯 1m 档的无一致性对照不在这里（§1b 只重跑发散的那几条）。注释写英文（给机哥）。

## 3. 可以推翻的选择（重跑单发出去之前都能改）

1. 地板也除 3（§1b 原文 “one third of the learning rate”，按整条日程理解）。
2. 不重新标定（只改一个量）。

## 4. 验证（CPU）

- `tests/test_lr_divisor.py` 18 个（fix1 加 DROID 拒绝一条）：默认 1e-3 和原日程；显式 1 和默认两步训练逐位相同（PO、TF，单线程）；d = 3 时日程在预热中、衰减中、地板都等于原日程/3（独立写的日程式）；PO、TF 每一步 AdamW.step 被调用时的实际 lr、步后恢复的登记值、新优化器第一步的参数增量正好缩成 1/3；检查点跨除数读不进来；运行中换除数被核验拦下；变体、预登记、标定文件名、条件和命令的放行与拒绝；三个汇总标签一致；`_job_env` 设回除数；-lr3 根的主分数；run.py 的参数、污染环境变量；任务表和阶梯行逐字对照、行数 12/6、run.py 收下每一行。
- 和底座 9e364a3 的跨树对照（一次性脚本，交接里有路径）：小主结构和 TF 各两步训练（预热中、衰减中各一步）的参数、优化器状态、损失，日程 7 个点，1m 档的协议、变体、去掉源码摘要后的预登记、1m 模型初值、PO 和 TF 的优化器登记值：不设环境变量和显式 `PO_JEPA_LR_DIVISOR=1` 都和底座逐位相同。
- 故意改坏 15 处（只改 TF、只改 PO、核验仍用 1e-3、地板没除、预热没除、除错数、步后不恢复登记值、续训不核 lr、根名写错、汇总标签漏 -lr3、读任务目录不设回除数、calibrate 不拒、残留环境变量不拦、不要求档位、identity 行漏除数），只跑本测试文件，15/15 被抓住。

没有在 GPU 上跑过，没读过真实检查点。

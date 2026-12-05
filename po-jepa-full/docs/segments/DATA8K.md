# DATA8K：8000 条扩训练集和阶梯的数据量对照（2026-12-04）

起因：Jerry 12-04 22:05 UTC 担心参数放大后每个场景 2000 条不够，22:07 同意在规模阶梯里加一条数据量对照，并说以后可能每个场景都要 8000 条。

1. **数据集定义**（`src/po_jepa/datasets.py`）：`COUNTS` 加 8000，`EXTENDED = {8000: 2000}`。8000 条 = 2000 条的数据集原样（编号 0…1999，划分不变：训练 0…1599、验证 1600…1799、测试 1800…1999）+ 只进训练段的 2000…7999。训练段 7600 条（`IdRanges`，tuple 子类，`in` 按区间判断）；`validation_ids`、`test_start_ticks`、`donor_id` 和 2000 条逐个相同，所以两边在同一批验证、测试窗口上比。每条轨迹的随机流只由系统和编号决定（`simulation.seed_entropy`），前 2000 条的物理、动作、画面和 2000 条逐位相同。其余条数的行为不变。
2. **训练抽样**（`runtime/learning.py`、`runtime/checks.py` 的 `make_query_sequence`）：先在 [0, train) 抽下标再用 `DatasetSpec.train_id` 换成编号；普通数据集 `train_id` 是恒等，抽样序列逐位不变（测试对照旧写法）。σ_z 标定的取样同样换成编号。
3. **标定**：`checks.v7_calibration_path` 按 `calibration_tag` 取文件，8000 条读 2000 条的那份（同一组 σ_z、λ，只有训练数据不同）；`run.py calibrate`、补跑标定在 8000 条上直接拒绝，`workflow.write_v7_calibration`、`calibrate_weights` 再拦一次，不会把 8000 条上量的值写进 2000 条的文件。
4. **打开文件数**（`run.py`）：缓存按轨迹内存映射、每条占一个文件描述符（`cache._VERIFIED_CACHE` 留着它），7600 条训练轨迹约 7700 个。`--trajectories 8000` 时把软上限提到 16384（不超过硬上限），做不到就开训前报错并给出 `ulimit -n`。
5. **特征复用**（`tools/encode_v7.py reuse`）：前 2000 条从本机 2000 条的特征硬链接（跨文件系统时复制并核 SHA），链接前核源缓存（完成标记、manifest、特征和状态的 SHA、条数、划分、真实编码器）并在 CPU 上重新仿真渲染这一条，逐帧画面 SHA、隐藏状态、下达动作、随机种子都要和源 manifest 逐位相同；新 manifest 只把 `dataset_count` 改成 8000、加 `reused_from`，编码记录原样保留。扩训练集的 `encode` 只编 2000 以后的编号；`finalize` 核前 2000 条都有 `reused_from`、来自同一份源，新编号都没有，report 记 `reused_from`。只接 33 帧单帧编码的主实验缓存。
6. **任务表**（`tools/make_small_validation_jobs.py --stage scale-data --scales 30m [--scenes <场景>]`）：30m 档 `po_jepa_full`、`matched_transformer` 各一条 8000 条训练，命令除条数、特征目录、结果根（`…-s30m-n8000`）外和 2000 条的同档命令逐字相同；段 A 复用和编码、B 汇总编码、D 训练、E 汇总、F 状态消融和读入子空间。选 30m：参数最多、最容易背训练集；TF 也加，因为阶梯读的是“我们减 TF”。运行包 `SCALE_LADDER_RUNBOOK.md` §8（含事先读法），`GPU_TASKS.md` §8o。
7. 同时把运行包改成按场景分机器（导师跑 VdP 四档、另一台跑 DW 四档）、加 §5b 两个评测工具，和 12-04 发出的两份任务单一致。

8. **DATA8K1-fix1（Codex DATA8K1：需修改，1 P1、2 P2）**：F1 reuse 的证据链闭合：源 manifest 现在的 SHA 必须等于源 report 登记的（重新编码后没重做 finalize 的会被拒）；`--training-run`（必填，可多个）的 2000 条训练报告里 `preflight.cache_identity.encode_report_sha256` 必须等于源 report 现在的 SHA（源特征在训练之后变过就拒）；编码器和预处理身份按 `cache._read_v7_cache` 逐项核；状态逐字节比；已完成的目标重跑时重核来源和文件 SHA。任务表的 reuse 行带同档 2000 条的 full 和 TF 任务目录，所以第二批要等它们训练完。F2 运行包 §1b 写明“分”的定义（测试段、网格 16、T ∈ {1,2,4,8} 各自对“复制起点帧”的增益取平均，百分点；不用 summarize_v7 的混合表）；F3 §8 小差异只写“这个更新预算下没看到明确收益”，两边都做“没训够”检查。打开文件数的估计改成约 7800、最多约 8000。

9. **DATA8K1-fix2（Codex DATA8K1-fix1：需修改，2 P1、2 P2）**：P1 `--training-run` 不再只看报告里的 preflight：报告与 COMPLETE 相符、job.json 等于报告的 job、条件不是 identity、不是只评测任务；再读训练目录本身，`updates/0001…N` 恰好是 `completed_updates` 条，每条更新登记的特征集合在 `source-collections/` 里且内容 SHA 相符，集合每一行都是训练段轨迹、`cache_manifest_sha256` 等于源 report 现在登记的那条（续训把前缀账本和集合复制进新目录，所以续训完成的目录同样覆盖全部更新）；（条件、种子）不得重复。P1 已完成的目标重跑时重新绑定当前的源：源这一条的 manifest SHA 等于登记的，目标 manifest 去掉 `reused_from` 后等于源 manifest（只改 `dataset_count`），目标文件 SHA 等于源登记的。P2 `run_jobs.py` 对重复出现的 `--training-run` 每一次都做失败拦截和续训目录替换（`option_slots`）。P2 任务表的 reuse 行带所有种子、所有条件的 2000 条训练目录。运行包 §8 写明 2000 条训练失败时怎么办。

10. **DATA8K1-fix3（Codex DATA8K1-fix2：需修改，1 P1、2 P2）**：P1 更新记录文件名是 `{步:04d}.json`，10000 步起五位数，字典序排序会把跑满 20000 步的训练误判为账本不全；改成按文件名集合比较、按数字顺序读（同 `resume.verify_updates`）。P2 续训任务开始时旧训练已完成，`v7jobs.run_job` 直接用旧目录的训练再评测，新目录没有 `training/<条件>/`：沿 `job.json` 的 `resume_from` 往回找（最多 8 层，每层条件、种子、数据集、预登记相同，不跟只评测的 `training_run`）。P2 扩训练集的 `encode` 也必须带 `--from` 和 `--training-run` 并先做同样的核对，任务表的编码行带上它们：2000 条训练失败时 `run_jobs` 把 reuse 和两条编码一起拦下，`-B` finalize 随后停下整份任务表，不白编 6000 条。这一层核对针对拿错目录和事后改动，是对训练程序留下的工件做一致性检查，不是对伪造的认证。

11. **DATA8K1-fix4（Codex DATA8K1-fix3：可合入，无 P1；1 P2、1 P3 一并改）**：P2 8000 条特征已经完整（例如之前跑过）而前置的 2000 条训练失败时，A 段只有 blocked、finalize 照样成功，D 段训练仍会被调度；`run_jobs.py` 加 `--stop-if-blocked`（某段有命令被跳过就在该段结束后停下，默认行为不变），运行包 §8 和任务表表头要求用它。P3 `encode_v7.py` 文件头示例和参数帮助写上 reuse、扩训练集 encode 都要 `--from` 和 `--training-run`。另报的范围外问题（`resume._prefix` 按文件名字典序排验证记录，跨过第 10000 步验证点后续训会被拒）不在本段修，已转协调者另开。

新测试 `tests/test_data8k.py`。只在 CPU 上验证；没编过真实的 8000 条，没上 GPU。

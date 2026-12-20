# WMS：jepa-wms 三个环境（WMS-a 数据接入和编码入口；WMS-b 训练接入，§8）

2026-12-16。分支是 `seg/WMS-a-data-encode`，开在 `full-model` 头 `4686718` 上。这一段只新增文件：`src/po_jepa/wms/{__init__,envs,data,encode}.py` 和 `tests/test_wms_data.py`。它不改模型、训练、主评测，`runtime/data.py::consumer_sources()` 里列的文件一个没动。P9 的总方案在项目文件 `unified-plan/stage2-planning/2026-12-16_p9-jepa-wms-plan.md`，一共四段：WMS-a 是这一段；WMS-b 做训练接入，包括窗口、批次、三个对比方法、校准和任务表；WMS-c 做 CEM 规划，接到我们的预测器上；WMS-d 是 Codex 审核和 GPU 清单。

状态：Codex 已审一轮（编号 WMS-a，2026-12-16，审的是 `6dba639`）。结论是需修改：1 条 P1、2 条 P2，三条都属实，都已改，改法在 §6 末尾。修改没有复审。划分、动作换算、帧选取三处 Codex 对着上游源码核过，没发现数值错误。

## 1. 上游和数据

- 上游是 facebookresearch/jepa-wms @ `13cf1d9c7e476f53c17714d2e0f1dc239a883ce0`，许可证 CC BY-NC 4.0。环境代码 WMS-c 会从固定提交的 checkout 里 import，不拷进本仓库。
- 数据用 DINO-WM 的 OSF 镜像（项目 bmw48），和 HF 上需要登录的 facebook/jepa-wms 字节数一致。不需要任何凭证。`envs.ENVS` 里记着每个 zip 的大小和 sha256，`data.download` 和 `data.extract` 都会先校验。

| 环境 | zip | 轨迹数 × 长度 | 帧格式 | 每步秒数 |
|---|---|---|---|---|
| pusht | pusht_noise.zip，2.79 GB | train 18685 / val 21，长度 49–246 | mp4，224² | 0.1 |
| wall | wall_single.zip，1.67 GB | 1920 × 50 | float32 [51,3,224,224]，0–255 的非整数 | 无时钟，记为 1 |
| pointmaze | point_maze.zip，0.72 GB | 2000 × 100 | uint8 [100,224,224,3] | 0.05 |

动作归一化的均值和方差和上游 `DATA_STATS` 逐位一致。其中 Wall 和 Maze 的值是我从数据重算核对过的。Push-T 的 `rel_actions` 先除以 100。

## 2. 设计（和上游不同的地方都列在这里）

1. **划分。** Push-T 用上游的 train/val 文件夹。Wall 和 Maze 照搬上游的 `randperm(n, Generator().manual_seed(234))`，前 int(0.9n) 条是 train。测试里有上游函数算出来的金标准序列。我们另从上游 train 里按 sha256 取 5% 作为**选择集**，用来选检查点；上游 val 原样留给规划评测，训练和选模都不碰。
2. **一个模型步 = 5 个环境步**（上游的 frameskip）。我们的预测器收到 5 段二维动作，每段长一个环境步；上游 JEPA-WM 那一路收到的是拼起来的 10 维向量。
3. **编码器**是 V-JEPA 2.1，256 px。224 的帧用 bilinear（antialias, align_corners=False）放大到 256，再四舍五入回 uint8，然后走 `vjepa.preprocess_rgb`。
4. **两帧编码（pair）**用于 Push-T 和 PointMaze：前一帧取 f−5，f<5 时用 f 自己。Wall 用单帧复制（dup）。
5. **相位。** 行帧是 `arange(phase, length, 5)`。Push-T 只取相位 0；Wall 和 Maze 取全部 5 个相位，作为数据增广。
6. **控制边界**取均值 ± 12σ（`ACTION_BOUND_SIGMA`）。Push-T 数据里最大的 |u| 是 10.16σ，±6σ 会拒掉真数据。
7. **规划代价**的主口径跟上游一致，是末帧特征的 L2；次口径是 LN-L1。这一条在 WMS-c 实现，这里只登记。

## 3. 存储（真数据 prepare 的输出，float16，256×1408）

| 环境 | train / selection / planning 条数 | 特征行 | GB |
|---|---|---|---|
| wall | 1642 / 86 / 192 | 82100 / 4300 / 9600 | 59.2 / 3.1 / 6.9 |
| pointmaze | 1710 / 90 / 200 | 171000 / 9000 / 20000 | 123.3 / 6.5 / 14.4 |
| pusht | 17751 / 934 / 21 | 450641 / 23857 / 512 | 324.9 / 17.2 / 0.4 |

train 加 selection 一共约 0.53 TB，要放 Jerry 本机 D 盘或者 GPU 机器，不能放项目文件夹。

## 4. 用法

```
python -m po_jepa.wms.encode download --env wall --data-root D:/wms/data --archive-dir D:/wms/zips
python -m po_jepa.wms.encode prepare  --env wall --data-root D:/wms/data --out-root D:/wms/out
python -m po_jepa.wms.encode encode   --env wall --data-root D:/wms/data --out-root D:/wms/out \
    --split train --encoder vjepa21 --upstream-root <vjepa2 checkout> --checkpoint <2.1 权重> --shard 0/4
python -m po_jepa.wms.encode manifest --env wall --out-root D:/wms/out --split train --encoder vjepa21 --shards 4
```

encode 支持断点续跑，规则如下：

- 没有记录（JSON）的条目照常编码。JSON 是最后写的，所以没有 JSON 就等于没做完。
- 有记录的条目，只有和当前任务逐项相同才跳过。核的内容：环境、轨迹编号、相位、划分、长度、帧号和前一帧帧号、形状和 dtype、逐行 SHA 的条数、压缩包 SHA、原图文件 SHA、编码器身份、三个 wms 源码文件的 SHA、npy 头里的形状，以及 npy 整份文件的 SHA。
- 有记录但对不上的条目，默认报错停下，不会登记到当前 index 下。确认要重编并覆盖时加 `--replace-stale`。改过 wms 源码以后续跑，旧特征全部算对不上，这是有意的。

每个分片写一个 `_complete/` 记录。manifest 合成前逐条验收：分片齐全、行名集合等于当前 index 的任务集合、JSON 的 SHA 等于完成记录、记录和当前 index 下的任务逐项相同、整个划分只有一个编码器身份、npy 存在且整份文件的 SHA 等于记录。有一条不过就不写 manifest。manifest 要读一遍全部 npy，Push-T 的 train 约 325 GB，要留出这段时间。`--fake-encoder` 只在 CPU 上做冒烟测试。

编码器身份里不放权重文件的本机路径。同一份权重放在不同机器或不同目录，各分片的身份相同。

## 5. 依赖 ENC21

`encode._load_frozen` 会先尝试 `from po_jepa import encoders`。函数名和签名照 ENC21 的接口写：`load_frozen(name, upstream_root=, checkpoint=)`、`frozen_encoder(loaded, device=, pair=)`、`identity(name)`、`load_report_record(loaded)`。ENC21 合入以前只能用 vjepa2；选 vjepa21 会报错并说明原因。

2026-12-16 已经对着 ENC21 的本地分支 `seg/ENC21-vjepa21-encoder` 6c12fe4 核过：签名和 `EncoderIdentity` 的字段名（name、checkpoint_sha256、publication、description）都对得上。把本段的文件放到那个分支上，`tests/test_wms_data.py` 和 `tests/test_enc21_encoder.py` 一起跑，55 项通过、1 项跳过。加载后还会核对权重 SHA 等于登记的那一份，和 `encode_v7` 是同一条核对。

## 6. 验证（只在 CPU 上做）

- `pytest tests/test_wms_data.py`：19 项全部通过。用三种原生格式的合成数据，覆盖注册表、上游划分的金标准、ControlSpec 和上游归一化是否一致、安全解压、受限 pickle、prepare、pair/dup 编码、断点续跑、manifest、篡改检测、ENC21 接口的调用，以及 Codex 三条意见的反例。
- 真数据：三个环境都把元数据通过 HTTP range 读出来跑了 prepare，表 §3 就是它的输出。每个环境的第 0 条轨迹都通过了 `read_frames` 和 fake 编码。Wall 的第 0 帧和 state[0] 对得上：按质心核对，obs[t] 对 state[t] 比对 state[t+1] 更吻合。
- 故意改坏 15 处，15 处都被测试抓到：前一帧偏移、dup 回退、归一化、/100、划分 k 和种子、区间动作下标、行帧范围、BGR→RGB、取整、插值方式、Push-T 均值、ControlSpec 偏移、pair 用前一帧、选择集排除。
- 没做的：真 V-JEPA 2.1 的 GPU 编码，以及全量 zip 的下载和解压。全部 zip 约 5.2 GB，留到有 GPU 的机器上做。

### Codex WMS-a 的三条意见和改法（2026-12-16）

| 级别 | 意见 | 改法 | 测试 |
|---|---|---|---|
| P1 | 续跑只核 schema、编码器身份和 npy 的 SHA。别的轨迹的特征、按旧长度选的帧、旧源码的产物都会被当成做完了，并登记到当前 index 下 | 新增 `expected_record` 和 `record_problem`。写记录、续跑、manifest 共用这一份“当前任务应有的记录”。对不上就报错，`--replace-stale` 才重编 | `test_resume_rejects_features_of_another_task`、`test_resume_rejects_old_length_and_frames` |
| P2 | manifest 不看 npy。编完以后 npy 丢了或被改过，manifest 照样成功 | manifest 合成前对每条调 `record_problem`：npy 存在、头里的形状对、整份文件的 SHA 等于记录 | `test_encode_dup_resume_and_manifest` 末尾 |
| P2 | 解压只查第一级路径里的冒号。Windows 上后面分量里的盘符（`wall_single/C:/x`）会把路径带出解压目录 | 任何一级带冒号都拒绝。落盘前把已有的符号链接和 junction 解析掉，结果必须还在 `data_root/<root>/` 里 | `test_extract_rejects_drive_letters_and_redirects` |

这四个测试在改之前的代码上都失败，改之后通过。修 Codex 意见按规矩不做故意改坏。

Codex 另外提醒了一件事，留给 WMS-c：`splits` 返回的 Wall 和 Maze 编号是排过序的，成员和上游相同，顺序不是上游 randperm 的顺序。按列表位置抽规划目标时要显式记轨迹编号。

Codex 没能核实的三项：真实 randperm 的金标准（它的环境没有 torch；本仓库测试里有）、真实数据的动作边界和 Wall 图像对齐（见上面“真数据”一条）、ENC21 的真实签名（它拿到的 bundle 里没有 ENC21 分支；见 §5）。

## 7. 审核要点（给 Codex）

1. `data.upstream_random_split` 和上游 `split_traj_datasets` 是否逐位一致。
2. `interval_actions` 的下标：第 k 个区间用的是 f_k + j（j = 0..4），这和 obs[t] ↔ state[t]、动作 a[t] 把 t 带到 t+1 的约定是否一致。
3. Push-T 的 `rel_actions/100` 再做归一化，和上游 `DATA_STATS` 的口径是否一致。
4. Wall 的 obses 有 51 帧，只用前 50 帧，是否会错开一位。
5. 选择集从上游 train 里拿出来以后，训练集变成 95%，这和上游 baseline 是否还能比。WMS-b 的报告里要写清楚。

## 8. WMS-b：训练接入（2026-12-16）

在 WMS-a 分支上接着做（67f8d7e）；TIERB 合入后把 full-model 8f5004d 并了进来，A6 接上了规模档位（§8.3）；Codex 审核后改了三处来源核对（§8.10），并入了 WMS-a 的 Codex 修改（cb4fbe4，含 full-model 8289121）。只新增文件：`src/po_jepa/wms/{arms,windows,batches,training}.py`、`tools/make_wms_jobs.py`、`tests/test_wms_{train,jobs}.py`。共享文件（模型、runtime、ac_baseline、consumer_sources 列的文件）一个没改。

### 8.1 入口

```
python -m po_jepa.wms.training calibrate --env wall --out-root D:/wms/out --run-root D:/wms/runs --encoder vjepa21 --scale 3m --updates 10000
python -m po_jepa.wms.training train     --env wall --out-root D:/wms/out --run-root D:/wms/runs --encoder vjepa21 --scale 3m --updates 10000 --arm lf --seed 1703
```

目录 `<run-root>/<env>/<编码器>/u<步数>-s<档位>-lf-sinvnyq/{calibration, train/<臂>/seed<种子>}`。退出码 0 完成、2 登记对不上、75 已存续跑点（原样重排）。`train` 第一次运行写 `registration.json`（作业、开关环境、协议 SHA、标定 SHA、特征清单 SHA、选择集窗口 SHA、来源文件 SHA、初始权重哈希），之后每次运行（包括已经完成的任务）按当前代码和数据重算，不同就拒绝；已完成的任务还要核 COMPLETE → selection → 检查点的 SHA 链。训练前先核标定记录：必须是在同一档位、步数、训练索引和特征清单、编码器身份、源码、协议（按标定种子 1703 重算）上标的，否则拒绝，要换 `--run-root` 重标；种子 1704、1705 共用种子 1703 的标定。

### 8.2 窗口

- 一个项是一份特征文件（轨迹 × 相位），K 行，第 k 行是环境第 p + 5k 帧。窗口 (项, s, d)：起点第 s 行，目标第 s + d 行，中间 5d 个环境步，控制是这 5d 步的文件动作 /action_scale，第 i 段覆盖 [i/5, (i+1)/5) 个周期，用上游均值方差（ControlSpec）归一化。
- 训练窗口：每行先在协议的时长 {1, 2, 4, 8} 里均匀抽 d，再在全部合法 (项, s) 里均匀抽，等于上游“在全部合法切片里均匀抽”（长轨迹按长度加权）。仿真是先抽轨迹再抽起点；这里轨迹长度不一（Push-T 49–246 步），所以照上游。
- 随机数只由（种子、步号、流）决定，续跑和不中断逐位相同。
- 选择集窗口（选检查点）：只从 WMS-a 的 5% 选择集划分取，每个时长按 sha256 排序取前 100 个，共 400 个，和仿真验证集同数。规划划分（上游 val）训练和选点都不碰，`FeatureStore` 会拒绝打开。

### 8.3 三条臂和数据相关的三个数

| 臂 | 条件 | 构造 |
|---|---|---|
| lf（A1） | po_jepa_full | 开关和 Stage 1 正式方法的根逐字相同（MAIN_STRUCTURE_FLAGS + --scale + --structure lf --space-structure inv-nyq），照 checks.build_full_model 的顺序建（测试核对权重哈希相同） |
| tf（A3） | matched_transformer | comparison.choose_architecture 按同档 PO 参数数选，1% 以内 |
| jepa_wm（A6） | jepa_wm_small | AdaLN 核，动作按上游 "t (f d)" 拼成 10 维（`WMSACSpec`），4 行片段（3 帧上下文 + 1 帧，和仿真 AC 配方相同）、滚动 2 步。规模档位下用 TIERB 的规则和候选（`configs/train/scale_baselines.yaml` 的三个前馈隐层宽，宽、头、层取同档 TF），按 10 维模型的参数数重选（`arms.choose_jepa_wm`），参数和同档 PO 差 1% 以内才放行 |

协议里只换三个数，其余键和仿真同档 A1 逐键相同（测试核对）：

1. σ_z：训练集按顺序等距 8 条、相位 0 的第 0、⌊K/3⌋、⌊2K/3⌋ 行（仿真是 33 帧的 0、10、20），Q·Z 的 token 两两平方距离中位数开根。
2. λ_s：po_jepa_no_consistency 在本环境训练批上只用 JEPA 训 300 步，再量 32 批，ρ·median|∇JEPA|/median|∇space|。整体流结构 λ_t = 0。种子 1703，三臂共用一份。
3. 限放大结构的 |a|_max：`model_action_norm_bound(envs.control_spec(env))`，即 ±12σ 的 2 维模长 12√2 ≈ 16.97（仿真是 √0.5）。

A3、A6 的一致性权重都为 0（和 comparison.build_condition 同一规则）。三臂不走 comparison.build_condition：它的 require_variant_allowed 在 LF、BE 根下拦 matched_transformer、jepa_wm_small，这里按上表直接构造。

### 8.4 训练、验证、选点

日程从协议读（10000 步：微批 4、每 500 步验证、早停最少 5000 步、耐心 4；20000 步：微批 32、每 1000 步、最少 10000 步）。第 0 步也验证。指标是选择集窗口上的 future_jepa_distance（双侧 LN 的 MAE）均值，三臂同一指标、同一窗口；选点和早停用 comparison.best_validation / early_stop_decision，和仿真同一规则（最小值，并列取早的步）。每个验证点存一份检查点，`selection.json` 记选中的步和 SHA。

### 8.5 给 WMS-c 的接口

`po_jepa.wms.training.load_for_planning(arm, run_dir, device)` → (eval 模型、身份字典)。三臂前向统一是 `model(raw [B,256,1408], controls, duration [B], grid) → [B,256,1408]`，controls 是 5 段/步的 ActionSegments（模型单位），JEPA-WM 臂在内部按 frameskip 拼成 10 维再滚动。加载时核对 COMPLETE、registration、selection、检查点的 SHA 链，核对训练时登记的源码 SHA 和当前源码相同（所以规划要在训练时的提交上做），按当前代码重算协议 SHA 和初始权重哈希，对不上就抛 `RegistrationMismatch`。

### 8.6 动作机制开关（M1 留位）

`arms.ACTION_MECHANISMS` 现在只有 "off"。作业、登记、检查点、规划加载、任务表都已经带着这个键；动作验证线程有结论后在这里加选项，训练步在 `training._step` 里分支。

### 8.7 任务表

`tools/make_wms_jobs.py --stage encode|train`（用法见文件头）。train 段：每个环境标定一次，然后环境 × 三臂 × 三种子（1703–1705）。档位和步数必填，不设默认，等规模阶梯定档。

### 8.8 和上游、和仿真不同的地方，以及没解决的问题

1. 训练少 5%（选择集从上游 train 里拿出），Push-T 只用相位 0（WMS-a）。报告里写明。
2. 窗口按长度加权抽（照上游），和仿真的先抽轨迹不同。
3. **限放大结构的动作界偏宽**：BE 里 c_B = 预算/|a|_max。|a|_max 取 ±12σ 是为了让 CEM 的样本不越界，但真数据的 |u| 典型值约 1.4，比值约 0.08，仿真里约 0.5，所以状态相关的动作通道相对更弱。没有改，因为改界会改 BE 的口径；CEM 样本超出 ±12σ 时 from_physical_segments 会直接报错。WMS-c 要知道这一点；要不要收紧到真数据的分位数，留给 Codex 和 Jerry。
4. A6 的档位（TIERB 已合入，8f5004d）：10 维动作让动作嵌入多 8·宽 个参数，所以不直接拿仿真（2 维）选出的规格，而是用同一份候选按 10 维模型重选。实际结果是四档选中的隐层宽都和仿真相同（1m 120、3m 160、10m 400、30m 688），和同档 PO 的参数差是 0.25%、0.002%、0.04%、0.04%，base 档 0.15%。选法、候选和配置文件 SHA 写进训练登记。
5. 数据加载是单进程 mmap（最多同时开 256 个文件），GPU 上可能是瓶颈，到 WMS-d 实测再说。
6. CPU 多线程下结果不逐位确定（差约 1e-10）；单线程逐位确定，续跑测试用单线程。
7. 没有做“训练前期一致性太弱”的早期检查。
8. 合法片段集合和上游不完全相同（Codex WMS-b-r1 P3）：相同的是“在全部合法切片里均匀抽、长轨迹按长度加权”这条原则。这里的窗口只要求转移所需的动作（4 行片段要 15 个环境步的动作），上游切片器按 num_frames × frameskip 保留完整动作块，所以尾部起点比上游多：长 50、frameskip 5、4 帧、全部相位时这里有 35 个起点，上游 31 个。

### 8.9 验证（只在 CPU 上做）

- `pytest tests/test_wms_train.py tests/test_wms_jobs.py tests/test_wms_data.py`：31 + 3 + 19 项全过（共 53 项，约 85 秒；WMS-a 的 Codex 修改并入后它的测试是 19 项）。合成 PointMaze + 会随 token 变化的假编码器，覆盖开关和 Stage 1 逐字相同、协议只换三个数、PO 权重哈希和 build_full_model 相同、10 维拼接顺序、窗口和片段的动作下标、精确段边界、选择集和规划划分隔离、标定公式、三臂训练加选点加规划加载、单线程续跑逐位相同、登记对不上时拒绝、任务表每条命令都能被入口原样解析。
- 故意改坏 14 处，只跑 `tests/test_wms_train.py`：第一轮抓到 9 处（动作下标、目标行、τ、片段和规划两处 10 维拼接顺序、合法窗口计数、λ_s 公式、BE 界、对照臂的 λ_s）。漏掉 5 处：文件动作不除 action_scale（合成 PointMaze 的 action_scale 是 1）、训练窗口不随步号变、选择集少最后一个起点、σ_z 少一行、选点指标换成最大值。各补了一项测试（`test_action_scale_divides_file_actions`、`test_sigma_z_rows_and_value` 和三处断言）以后，这 5 处也都抓到，14 处全抓到。A6 分档重选另改坏 4 处（选最大差、按 2 维模型数参数、不拦 1%、并列取大的），前 3 处直接抓到，第 4 处补了一个并列的断言后抓到。
- 没做的：真特征、GPU、正式步数的试跑。

### 8.10 Codex 审核 WMS-b-r1（2026-12-16，审的是 4603e7a）和修改

结论是“需修改后合入”：动作下标、归一化、10 维拼接、A6 分档参数匹配、抽样和划分都没有查出错；2 项 P1、1 项 P2、1 项 P3，核实后都属实，已改：

- P1-1 训练接受没核对来源的旧标定：`read_calibration` 核档位、步数、种子、变体；新增 `check_calibration` 核开关环境、协议 SHA（标定记录新增这个键）、训练索引和清单 SHA、编码器身份、源码 SHA、日程、BE 动作界，正式运行还核预训练步数、批数、ρ 等于协议值。
- P1-2 规划加载不核源码 SHA：`load_for_planning` 比较登记的 `sources` 和当前 `bt.source_hashes()`，身份字典多了 `sources_sha256`、`calibration_sha256`。登记的 wms 源码是目录下全部 *.py，只排除 WMS-c 点名的两个规划专用文件 `planning.py`、`planning_report.py`（`batches.PLANNING_ONLY`）：它们不参与训练和前向，训练后还会改；规划自己在 run.json 里记它们的 SHA。
- P2 有 COMPLETE.json 就直接返回成功：现在先重算登记，再用 `verify_complete` 核 SHA 链；缺文件、空标记、对不上都抛 `RegistrationMismatch`（退出码 2）。
- P3 见 §8.8 第 8 条，只改文档。
- BE 动作界：Codex 建议保留 ±12σ 作主口径，按分位数收紧只作为单独预登记的敏感性实验（要同时约束 CEM 采样、只用训练集定界）。照这个建议，不改。

两轮一共新增 5 项回归测试（`test_calibration_provenance_is_checked`、`test_completed_job_is_reverified`、`test_load_for_planning_checks_sources`、`test_wms_sources_exclude_only_planning_files`、`test_source_list_is_closed_under_direct_imports`），WMS 三个测试文件共 53 项通过（并入 WMS-a 的修改后）。按约定，修 Codex 意见不做故意改坏。

**复审 WMS-b-fix1（审到 1ca70dc）**：上一轮三项的主要路径都已修好，没有新的 P1；剩 1 项 P2、1 项 P3，核实属实，已改：

- P2 源码清单漏了 `spectral_backends.py`（`eigh` 失败时的后备求解器，会进标定和预测）。已加进清单，并把规则改成“清单对直接 import 封闭”：清单里每个文件直接 import 的 po_jepa 模块，要么在清单里，要么在 `batches.SOURCES_NOT_ON_PATH` 里写明为什么不在三臂的训练和前向路径上（`test_source_list_is_closed_under_direct_imports` 按 AST 核）。照这条规则一并补了 `coarse_code.py`、`generic_consistency.py`、`rollout_supervision.py`、`runtime/cache.py`、`runtime/learning.py`，清单现在 31 个文件。仿真自己的 `data.consumer_sources()` 也没有 `spectral_backends.py`，那是共享文件，不在本段改，已告诉协调者。
- P3 截断的 `registration.json` 抛 JSONDecodeError、不走退出码 2。已改：运行目录里的 JSON 记录读不了、不是合法 JSON、顶层不是对象，一律报 `RegistrationMismatch`。

### 8.11 审核要点（给 Codex）

1. `batches.window_controls`：段边界直接写 i/5、(i+1)/5，动作值仍走 from_physical_segments 换算；终点秒 = 起点秒 + d·周期。
2. `PreparedActions.env_steps`：第 s 行起的动作是环境第 p + 5s 步起的 5d 个，和 WMS-a 的 interval_actions 一致吗。
3. `arms.choose_jepa_wm`：档位下按 10 维模型重选前馈隐层宽，规则和 TIERB 的 `comparison.choose_jepa_wm` 是否一致。`arms.frameskip_actions` 和 `batches.load_clips`：10 维拼接是 [a0x, a0y, …, a4x, a4y]，和上游 "t (f d)" 一致吗。
4. 标定 σ_z 选行、λ_s 的批和种子，和仿真 workflow.calibrate_weights 是否同一口径。
5. §8.8 第 3 条的 BE 动作界。
6. 三臂绕开 build_condition 是否漏掉了它做的别的检查。

# WMS-a：jepa-wms 三个环境的数据接入和编码入口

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

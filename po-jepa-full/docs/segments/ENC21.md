# ENC21：正式管线支持 V-JEPA 2.1 编码器（2026-12-16）

来源：编码器确认（2026-12-16，预登记 `unified-plan/encoder-v21/2026-12-14_vjepa21-switch-assessment.md` §5e，项目文件夹）按规则选
V-JEPA 2.1；Jerry 2026-12-16 确认换 2.1，编码口径沿用现有协议（一帧看不出时间导数的二阶系统用两帧 `tubelet=pair`，一阶系统单帧复制）。
评估报告 §3“必须额外处理”第 1 条就是这一段。

**范围**：只改编码层和读缓存时核的编码器身份。模型、参数量、训练、评测、预处理、帧到 tubelet 的规则都不动。旧的 V-JEPA 2 路径逐位不变。
DROID（`po_jepa/droid/`）不在范围内，仍只收 V-JEPA 2（`cache.CHECKPOINT_SHA`）。

## 1. 做法：编码器是数据集调节项 `encoder`

- `variants.Variant.encoder ∈ {vjepa2, vjepa21}`，默认 `vjepa2`。默认值不写进规范字符串，所以现有的场景串、`tag`、特征目录、结果目录、
  标定文件名、缓存 manifest 全部不变。
- 2.1 的场景写成 `<场景>~encoder=vjepa21`（一阶，单帧复制）或 `<场景>~encoder=vjepa21,tubelet=pair`（二阶，两帧）；规范顺序按名字排序，
  例如 `double_well~encoder=vjepa21,prand=train`、`pendulum~encoder=vjepa21,prand=train,tubelet=pair`。
- 为什么写成调节项（和 S25b 的 `tubelet` 同一个理由）：所有缓存读取按“当前数据集的调节项串”核缓存，写成调节项后 2.1 和 V-JEPA 2 的
  特征目录、结果目录、标定（`calibration_tag`）自动分开，互相读不到；测试集（长时程、时间采样、空间采样、留出参数段）从训练数据集继承调节项，
  编码器也跟着继承，不用每个评测工具另加开关。
- `encoder` 只改 `encode_v7` 用哪个冻结编码器，不改物理、动作、画面和任何随机流。`Variant.is_default` 不看 `encoder`（它只决定画面走原实现还是
  可调实现），所以 `double_well~encoder=vjepa21` 的画面就是 `double_well` 的原实现画面，逐位相同（测试核 7 个场景，含 pair 的 t = −1 帧）。
- `tabletop` 也接 `encoder`（`TABLETOP_KNOBS` 加一项）。

## 2. 改了什么

| 文件 | 改动 |
|---|---|
| `src/po_jepa/encoders.py`（新） | 登记表 `REGISTRY`：`vjepa2`（权重 SHA = `cache.CHECKPOINT_SHA`）、`vjepa21`（发布文件 `vjepa2_1_vitg_384.pt` 整份 SHA256 `b417628f…cba`）；`checkpoint_sha256(spec)`、`load_frozen(name, …)`（vjepa2 分支和 encode_v7 原来的构建加载逐字相同）、`frozen_encoder(loaded, device, pair, resolution)`（复用现有 `FrozenFrameEncoder` / `FrozenClipEncoder` / `Native*Encoder`）、`load_report_record` |
| `src/po_jepa/vjepa21.py`（新） | 2.1 的构造与加载：同一上游提交 204698b 的 `app/vjepa_2_1`，官方 hub 参数（见 §3），整份文件 SHA 先核，`read_entry` 只读 `target_encoder`（torch 的 weights_only 反序列化器读结构，只按需读这一项的张量数据），前缀 `module.`、`backbone.`，严格加载 |
| `src/po_jepa/variants.py` | `encoder` 调节项、`ENCODERS`、`is_default` 不看 encoder、覆盖表和分组 |
| `src/po_jepa/runtime/cache.py` | v7 读取核的权重 SHA 换成 `encoders.checkpoint_sha256(spec)`（默认就是 `CHECKPOINT_SHA`）；`training_batch_fields` 的 `encoder_checkpoint_sha256` 记缓存里核过的实际权重（V-JEPA 2 缓存仍是 `CHECKPOINT_SHA`）；同进程复用键里的 SHA 同理。`CHECKPOINT_SHA` 常量不变（DROID 用）。被 S18a 钉的 SHA 按本段更新（`test_addon_long_window.CACHE_SHA`），`read_window` 的读法一个字不改 |
| `runtime/long_cache.py`、`space_cache.py`、`timing_cache.py` | 同上，核 `encoders.checkpoint_sha256(spec)` |
| `runtime/data.py` | `consumer_sources` 加 `src/po_jepa/encoders.py`（cache.py 靠它决定读哪套权重的特征；按错误清单 2026-12-05 那条，训练读到的新文件要进训练来源指纹）。`vjepa21.py` 只有编码工具用，不进 |
| `tools/encode_v7.py` | 编码器按 `spec.knobs.encoder` 建（`encoders.load_frozen` + `frozen_encoder`）；manifest 的 `encoder_checkpoint_sha256` 记登记的权重；`generator_source_sha256` 对 2.1 多记 `encoders.py`、`vjepa21.py`（V-JEPA 2 的列表不变）；`finalize` 逐条核真实编码的权重 SHA 等于数据集登记的编码器，`report.json` 对 2.1 多一项 `encoder`；DATA8K reuse 的源核对同理 |
| `tools/plan_v7.py`、`probe_actions.py`、`ac_context_check.py` | 在线编码跟数据集的 `encoder` 走（同一个 `encoders.load_frozen`）；`plan_v7.check_same_tubelet` 另核训练、测试的 `encoder` 相同 |
| `runtime/workflow.py` | `transfer --test-variant` 不许写 `encoder`（同 `tubelet`） |
| `src/po_jepa/protocols.py` | `merged(scene, extra)` 的测试调节项不许写 `encoder`（基础场景是 V-JEPA 2 时同名报错拦不住，单独拦） |
| `runtime/ac_training.py` | 官方预训练 `vjepa2_ac` 在 `encoder ≠ vjepa2` 的数据集上报错（它的预测器是在 V-JEPA 2 特征上预训练的，评估报告 §3 第 2 条）；从头训的小号 AC 照常 |
| `tools/make_tabletop_jobs.py` | `--encoder vjepa21` 可用：每个数据集调节项加 `encoder=vjepa21`，`--checkpoint` 不给时取 `../checkpoints/vjepa2_1_vitg_384.pt` |
| `tests/test_droid_encode.py` | `test_architecture_is_the_v7_one` 改到 `encoders.py` 里找 V-JEPA 2 的架构参数（构建从 encode_v7 原样搬过去了），DROID 的架构仍逐项等于 v7 的 |
| `DATASET.md` | 覆盖表（`tools/knob_coverage.py --write`）多一行 `encoder` |

不改：`vjepa.py`、`tubelet_probe.py`、`native_encoder.py`、DROID、`tools/tubelet_probe.py`（S22 历史探针，自己的单摆数据，不走数据集调节项）、
`tools/encoder_identity.py`（核官方 AC 里的编码器，只对 V-JEPA 2 有意义）、任务表生成器（Stage 1 任务表由 P5 线程写，场景串带 `encoder=vjepa21`）。

## 3. 2.1 的构建（照官方 hub，上游 `src/hub/backbones.py` 的 `_make_vjepa2_1_model` + `vjepa2_1_vit_giant_384`）

- `app.vjepa_2_1.models.vision_transformer.vit_giant_xformers`：宽 1408、40 层、22 头；`img_size=(384,384)`、`num_frames=64`、`tubelet_size=2`、
  `use_sdpa=True`、`uniform_power=False`、`use_rope=True`、`img_temporal_dim_size=1`、`interpolate_rope=True`、`modality_embedding` 默认开。
  hub 写的 `use_SiLU=False`、`wide_SiLU=True` 是大写，被 `**kwargs` 吞掉，生效的是小写参数的默认值 False、True；这里直接写小写参数、同样的值，模型相同。
- 输入 256×256 → 16×16 token。RoPE 插值把位置缩放到预训练网格 256/16 = 16 格：16 格输入时系数 (16−1)/(16−1) = 1，位置与不插值相同。
- **原生分辨率测试集（`resolution=192/320/384`，`native_encoder`）的口径差别**：2.1 的位置被缩放到 0…15 的同一范围（12×12 被拉伸、24×24 被压缩），
  V-JEPA 2 是整数位置不缩放（192 是 256 的子集，320、384 外推）。这是官方 2.1 的行为，照用、不另作选择；报原生分辨率结果时要写明。
- 喂法：送 `[B,3,2,H,W]`（单帧复制两份，或 `tubelet=pair` 的（前一帧，这一帧）），时间维 2 ≠ `img_temporal_dim_size=1`，走视频 `patch_embed` +
  `video_mod_embed`，和 V-JEPA 2 的喂法同一种。不用官方单帧图像路径（`[B,3,1,H,W]`）：编码口径沿用现有协议（评估报告 §3 第 3 条的建议，Jerry 12-16 定）。
- 输出：推理时是最后一层过 `norms_block[-1]` 的 `[B,256,1408]`，不取深层监督的四层拼接。
- 预处理和 V-JEPA 2 相同（`cache.preprocess_spec`：固定 DROID 变换，256 时回退整帧，(x − 255·mean)/(255·std)）。
- 读权重：发布文件 16.9 GB，里面除了 `target_encoder` 还有别的条目。整份 `torch.load` 要同样大的内存；`mmap=True` 用私有映射，在不允许内存超额分配的机器上
  （例如云端 15 GB 容器）直接报 “unable to mmap … Cannot allocate memory”。所以 `vjepa21.read_entry` 用 torch 的 weights_only 反序列化器读结构（每个存储先给
  meta 存储，不占内存），只把 `target_encoder` 用到的存储记录读出来。V-JEPA 2 的加载不变（仍整份 `torch.load`）。

## 4. 编码命令

```
python tools/encode_v7.py encode --system pendulum --variant encoder=vjepa21,tubelet=pair --trajectories 2000 \
    --upstream-root ../vjepa2 --checkpoint ../checkpoints/vjepa2_1_vitg_384.pt \
    --output ../features-v7/pendulum~encoder=vjepa21,tubelet=pair-2000 --device cuda:0 --shard 0/4
```

- `../vjepa2` 是 facebookresearch/vjepa2 在提交 204698b45b3712590f06245fbfba32d3be539812（含 `app/vjepa_2_1`）；依赖和 V-JEPA 2 相同（timm、einops）。
- 权重 `https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt`（16,878,318,788 字节，SHA256 `b417628f1618c8bd52c0f419800b802f65794288c6ef2ff85c1341a1ae587cba`）。
  直接用发布的整份文件，不要用研究脚本 `extract_encoder.py` 抽出来的小文件（那份的 SHA 对不上，会被拒）。只读 `target_encoder`；加载时模型参数和读出的整份 `target_encoder` 状态字典同时在内存里（各约 4.05 GB，FP32），云端 CPU 实测加载峰值 8.1 GB（ENC21-fix1，Codex ENC21-1b P3 更正；首版写的“约 4.5 GB”偏低），加载完回落到一份。
- 训练、评测命令不变，只是 `--system/--variant` 带上 `encoder=vjepa21`；测试集编码的 `--variant` 也要带（例如 `encoder=vjepa21,horizon=128`）。

## 5. 验证

见 `tests/test_enc21_encoder.py`（CPU，不要权重；`PO_JEPA_TEST_VJEPA2_ROOT` 指向上游 204698b 时多跑一项随机权重构建核对：
状态字典键和形状与官方 hub 写法相同，单帧复制和同一帧成对逐位相同，和 hub 模型直接前向逐位相同）。

**真权重核对（云端 CPU，torch 2.11.0，2026-12-16，脚本不进仓库）**：`vjepa2_1_vitg_384.pt` 整份 SHA256 = `b417628f…cba`；
`encoders.load_frozen("vjepa21")` 严格加载，缺失键、多余键都为空，约 10.1 亿参数、494 个张量；`read_entry` 读出的
`target_encoder` 和 `torch.load(mmap=True)` 逐位相同；单摆 `pendulum~encoder=vjepa21,tubelet=pair` 第 3 条轨迹前 4 个 tubelet，
经 `encode_v7._encode_trajectory`（成对、单帧复制两种）的输出和研究脚本的写法（`[B,3,2,256,256]` 直接进编码器）逐位相同，
形状 `[4,256,1408]`、全部有限。在 3060 上的目标设备验证、正式编码都还没做。

**故意改坏 15 处，全部被 `tests/test_enc21_encoder.py` 抓到**：RoPE 不插值、构造分辨率 384→256、`read_entry` 存储偏移置 0、
成对和单帧复制对调、编码改 bf16 自动混合精度、`is_default` 看 encoder、SHA 总按 vjepa2、`cache`/`long_cache`/`timing_cache`/
`space_cache` 各自写死 V-JEPA 2 的 SHA、`finalize` 不核权重、官方 AC 不拦 2.1、`--test-variant` 能改 encoder、2.1 不记额外生成源码。

**Codex 审核 ENC21-1b（2026-12-16，报告 `codex-review/2026-12-16_ENC21-1b.md`）：需修改，无 P1，1 条 P2、2 条 P3，都属实，已改（ENC21-fix1，未复审）**：
- P2：`tools/ac_context_check.py floor` 的报告把编码器权重 SHA 写死成 V-JEPA 2 的，2.1 数据集上实际用 2.1 编码、报告却记 67129f…。
  改为 `encoders.checkpoint_sha256(spec)`；测试 `test_floor_report_names_the_dataset_encoder`（改回旧写法会失败）和默认数据集的断言。
- P3：`read_entry` 不是 `torch.load` 的通用替代。文档收窄为“小端、普通稠密、带类型存储、无共轭/取负标记的张量，元素值相同，
  不保留共享存储关系”，共轭、取负、稀疏、量化的张量显式报错（测试已加）。发布的 2.1 权重在范围内，修改后重新严格加载过。
- P3：加载峰值内存写低了，实测 8.1 GB，§4 已更正。

## 6. 训练来源清单补缺（SRCLIST，2026-12-16，随 ENC21 一起合入）

依据任务表线程的评估（项目文件夹 `unified-plan/stage-plan/2026-12-16_source-list-gap-evaluation.md`）：ENC21 本来就改训练来源清单，
Stage 1 正式训练要等 ENC21，所以趁这次把清单对“直接 import”补齐，Stage 1 开跑后不再动。

- 进清单的 4 个（改了会进数值）：`spectral_backends.py`（求谱失败的后备，同时进 `training._provenance` 的必需名单）、
  `coarse_code.py`（粗尺度状态损失）进 `runtime/data.consumer_sources`；`runtime/resume.py`（续训）、`droid/poses.py`
  （AC 基线的状态积分，只在 v7）进 `runtime/comparison.consumer_sources`。
- 豁免的 16 个，理由写在 `tests/test_source_list_closed.py` 的 `EXEMPT`：数据生成 6 个（由特征 manifest 钉住）、只在编码时用的 3 个
  （`native_encoder`、`tubelet_probe`、`vjepa21`，由 manifest 的生成源码和权重 SHA 钉住）、`runtime/evaluation.py`（另有
  `evaluation_source_sha256`）、编排 3 个、`long_cache`（只读长时程测试特征）、两个 `__init__.py`。
- 测试 `tests/test_source_list_closed.py`：清单里每个文件直接 import 的 po_jepa 文件，不在清单里的必须正好等于豁免表；
  新增 import 没登记也没写理由就失败。
- 影响：`consumer_sha256` 又变一次（和 ENC21 是同一次），之前开跑的训练和评测留在原提交；特征缓存不受影响。
- `configs/train/v4.yaml` 不进 MANIFEST（评估过，维持原样）：它是 v4–v6 下 `run.py calibrate` / `sweep` 会改写的配置
  （`tools/refresh_manifests.py` 的 `MUTABLE`），进了 MANIFEST 则 v6 一标定完 `verify_bundle` 就报源码被改。它的内容另有约束：
  check 报告记 `v4_overlay_sha256`，`checks.load_protocol` 合并出的模型和损失配置进登记和检查点比对。v7 的标定写 `v7_calibration.yaml`。

"""v7 特征编码：仿真 → 渲染 → 冻结 V-JEPA 2 ViT-g 编码 → 逐轨迹缓存。

和 v3 的编码完全相同的编码器（同一权重 SHA、同一上游提交、同一 DROID 预处理、单帧复制两份凑 tubelet）。
不同点：系统和条数可选；特征默认存 float16（约 24 MB/条，2000 条约 48 GB），训练读取时转回 float32。

用法（在 code-v7/po-jepa 目录里）：
  # 编码；多卡时每张卡跑一个分片，例如 4 张卡：--shard 0/4 … --shard 3/4
  python tools/encode_v7.py encode --system van_der_pol --trajectories 2000 \
      --upstream-root ../vjepa2 --checkpoint ../checkpoints/vjepa2-vitg-fpc64-256.pth \
      --output ../features-v7/van_der_pol-2000 --device cuda:0 --shard 0/1
  # 全部分片完成后汇总（几秒，不用 GPU）
  python tools/encode_v7.py finalize --system van_der_pol --trajectories 2000 --output ../features-v7/van_der_pol-2000

S25c 长时程测试集（--variant 带 horizon=64/128）：只能 --splits test（只用来评测，tools/long_rollout.py），整条 65/129 帧都存
（float16 每条约 47/93 MB，每类 200 条约 9/19 GB）；必须 --batch 33（默认，别的值直接报错），所以前 33 帧和主实验缓存
（33 帧，--batch ≥ 33 都是一批）同一批送进编码器（S25c 修改，Codex 审核：原来 --batch 64 也收，首批就成了 64 帧）。

S25d 时间采样测试集（--variant 带 fps/jitter/exposure/switch_offset）：也只能 --splits test（只用来评测，tools/timing_eval.py），
不能和 horizon≠32 一起用；帧数 = 32·fps/4 + 1（17/33/65/129），manifest 的 frames 记每帧的实际时刻 time_ticks（timing.frame_times），
编码器的时刻参数取实际时刻；switch_offset > 0 时下达动作是 SubtickControls，controls 记 starts_subticks/ends_subticks。

S25e 空间采样测试集（--variant 带 resolution/zoom/pan/drift）：也只能 --splits test（只用来评测，tools/space_eval.py），
不能和 horizon≠32、时间采样一起用；每条 33 帧（每 tick 一帧），画面是 R×R（R = resolution），按原生分辨率编码
（po_jepa.native_encoder：预处理输出边长 R、编码器输入 [B,3,R,R]，不缩放回 256），特征 [33,(R/16)²,1408]，manifest 的 grid 是
[R/16,R/16]、多一个 space 记录，预处理记录和摘要是原生分辨率版（runtime/space_cache.py），所以 cache.read_window 不收。

S25b 两帧编码（--variant 带 tubelet=pair，只用于二阶场景）：每个 tick t 的特征由 (第 t−1 帧, 第 t 帧) 按时间顺序组成的 tubelet
编码（dup 是同一帧复制两份），特征里带速度。画面取 systems.SecondOrderSystem.frames_with_prev（多 t = −1 一帧：初值，零动作
预跑一个 tick 到 t = 0），每帧照 v3 规则单独预处理（同一条轨迹重置同一个 generator，所以两帧的裁剪相同），编码器是 S22 探针
用的 tubelet_probe.FrozenClipEncoder（同一个冻结编码器；两帧相同时与 dup 逐元素相同）。缓存格式不变（[帧数,256,1408]、
states.npy、frames 逐帧来源都与 dup 相同），manifest 多一个 tubelet 记录；物理、动作、画面和随机流与不带 tubelet=pair 时
逐位相同。长时程（horizon=64/128）照样分批：第 k 批是第 33k…33k+32 个 tubelet，前 33 个与主实验缓存同一批。
S25b3 两帧编码加时间采样、空间采样（docs/segments/S25b3.md）：前一帧始终是 0.25 s（1 tick）前的画面（Jerry 2026-11-22 定），
不是视频流里的上一帧。时间采样：第 k 个特征 = tubelet(t_k − 1 tick 的画面, 第 k 帧)，前一帧由 timing.pair_frames 另画，manifest 的
tubelet 记录逐帧记前一帧的时刻和画面 SHA（variants.timed_tubelet_record）；编码器仍是 FrozenClipEncoder（256）。空间采样：帧都在
整 tick 上，前一帧就是 frames_with_prev 的上一帧（各按自己时刻的相机画），按原生分辨率两帧编码（native_encoder.NativeClipEncoder），
tubelet 记录与 33 帧主缓存相同。分批都按 tubelet 计（每批 --batch 个）。

S25-fix3：每条 manifest 的 generation.encode_batch 记 --batch，finalize 的 report.json 汇总（encode_batches）。

TT2 MuJoCo 桌面沙盒（--system tabletop，docs/segments/TT2.md）：画面按种子在本机现生成（MuJoCo 渲染），不读预先生成的文件；
正式写法是两帧编码 --variant tubelet=pair（留出族 family=ood_* 只编 --splits test）。manifest 的 environment 另记 MuJoCo 版本、
MUJOCO_GL 和 OpenGL 渲染器（像素随渲染后端差末位：同一数据集的分片要在同一台机器、同一环境上编），generator_source_sha256
多记 src/po_jepa/tabletop.py。命令由 tools/make_tabletop_jobs.py 生成。

ENC21 编码器（--variant 带 encoder=vjepa21，docs/segments/ENC21.md）：冻结编码器跟数据集的 encoder 调节项走（po_jepa.encoders）。
默认 vjepa2 = 上面的 V-JEPA 2 ViT-g（构建、加载、manifest 逐字和以前相同）；encoder=vjepa21 = V-JEPA 2.1 ViT-g（同一上游提交
204698b 的 app/vjepa_2_1、官方 hub 构建参数，--checkpoint 给发布的 vjepa2_1_vitg_384.pt，整份 SHA 核
encoders.REGISTRY）。预处理、帧到 tubelet 的规则（一阶单帧复制、二阶 tubelet=pair 两帧、时间和空间采样）、分批、缓存格式都不变，
只换编码器；manifest 的 encoder_checkpoint_sha256 和加载报告记 2.1 的权重，generator_source_sha256 多记 encoders.py、vjepa21.py，
finalize 逐条核权重 SHA 等于这个数据集登记的编码器，report.json 多一项 encoder。
  python tools/encode_v7.py encode --system pendulum --variant encoder=vjepa21,tubelet=pair --trajectories 2000 \
      --upstream-root ../vjepa2 --checkpoint ../checkpoints/vjepa2_1_vitg_384.pt --output ../features-v7/pendulum~encoder=vjepa21,tubelet=pair-2000 ...

中途断了直接重跑同一条命令：已完成（有 COMPLETE.json）的轨迹会跳过，未完成的残留会被清掉重做。

DATA8K 扩训练集（2026-12-04，--trajectories 8000；划分见 po_jepa/datasets.py：编号 0…1999 就是 2000 条的数据集，验证段、测试段
不变，2000…7999 只进训练段）。前 2000 条不重新编码，从本机已有的 2000 条特征复用（reuse），保证和 2000 条的模型用的是同一份特征：
  RUNS="--training-run <2000 条 full 的任务目录> --training-run <2000 条 TF 的任务目录>"
  python tools/encode_v7.py reuse --system van_der_pol --trajectories 8000 \
      --from ../features-v7/van_der_pol-2000 --output ../features-v7/van_der_pol-8000 $RUNS
  python tools/encode_v7.py encode --system van_der_pol --trajectories 8000 ...（同上面的编码命令，只编 2000…7999）\
      --from ../features-v7/van_der_pol-2000 $RUNS
  python tools/encode_v7.py finalize --system van_der_pol --trajectories 8000 --output ../features-v7/van_der_pol-8000
reuse 和扩训练集的 encode 都必须给 --from 和 --training-run（用这份 2000 条特征训练完的任务目录，可写几次），开始前先核：
源特征 finalize 过、每个任务真的在这份特征上训练完（训练账本里用过的每条轨迹的 manifest SHA 等于源 report 现在登记的）。
平时用 make_small_validation_jobs.py --stage scale-data 生成这些命令（SCALE_LADDER_RUNBOOK.md §8）。
reuse 逐条核源缓存（完成标记、manifest、特征和状态的 SHA、条数和划分），并在 CPU 上重新仿真、渲染这一条，核每帧画面的 SHA、
隐藏状态、下达动作和随机种子都和源 manifest 逐位相同（生成器对前 2000 条逐位不变的直接证据）；然后把 raw_z.npy、states.npy
硬链接过来（不占新磁盘；不在同一文件系统时退回复制并核 SHA），manifest 只把 dataset_count 改成 8000，另记 reused_from
（来源数据集、源 manifest 的 SHA、链接方式）；编码记录 generation 原样保留（那次编码的环境）。扩训练集的 encode 只编
2000 以后的编号，前 2000 条只能来自 reuse；finalize 核前 2000 条每条都有 reused_from、指向同一份源。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def _parse():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("encode", "reuse", "finalize"))
    parser.add_argument("--system", required=True)
    parser.add_argument("--trajectories", type=int, required=True)
    parser.add_argument("--id-space", type=int, choices=(2000,),
                        help="D5：子集的编号空间（--trajectories 500 --id-space 2000 = 数据集 <场景>-500of2000，见 po_jepa/datasets.py SUBSETS）")
    parser.add_argument("--variant", default="", help="可调数据集的调节项，例如 gain=2,axes=x（见 src/po_jepa/variants.py）")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from", dest="source", type=Path,
                        help="reuse、扩训练集的 encode：同一场景 2000 条的特征目录（encode_v7 编好、finalize 过），前 2000 条从这里复用（DATA8K）")
    parser.add_argument("--training-run", dest="training_runs", type=Path, action="append", default=[],
                        help="reuse 和扩训练集的 encode 必须给（可写几次）：用这份 2000 条特征训练完的 run.py run 任务目录；它实际训练用过的 "
                             "每条轨迹必须是 --from 现在登记的那份（DATA8K1-fix1/-fix2/-fix3：证明复用的就是 2000 条模型用过的那份）")
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", default="0/1", help="i/n：只编码 trajectory_id %% n == i 的轨迹")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--splits", default="train,validation,test",
                        help="只编码这些划分；变体测试集用 --splits test（只能用于评测，编号与基础场景测试段一一对应）")
    parser.add_argument("--batch", type=int, default=33, help="每次送进编码器的帧数")
    parser.add_argument("--train-count", type=int,
                        help="P2: v1.4 registered datasets only: encode the first N training ids (physlaw.textbook.train_ids: "
                             "0-1599, then 100000...) instead of the default 1600. Multi-scene generators (oscillator_net, "
                             "unequal_collisions): N is the generator-order prefix length (a superset; per-scene counts n_s -> "
                             "N = datasets.train_prefix_length), default = the prefix holding every scene's whole table list; "
                             "validation / test are exactly the per-scene lists of configs/splits/multi_scene_ids.json")
    parser.add_argument("--eval-count", type=int,
                        help="P2 smoke tier: v1.4 registered datasets only: encode only the first M validation and test ids (1-200)")
    parser.add_argument("--fake-encoder", action="store_true",
                        help="仅供 CPU 流程测试：用确定性随机投影代替编码器，产物标记为 synthetic，训练入口会拒绝")
    return parser.parse_args()


def main():
    args = _parse()
    os.environ["PO_JEPA_DATASET"] = (f"{args.system}{'~'+args.variant if args.variant else ''}:{args.trajectories}"
                                     f"{'of'+str(args.id_space) if getattr(args, 'id_space', None) else ''}")
    # P2: a training prefix / smoke evaluation subset is the same override the training side uses (datasets.apply_train_counts,
    # apply_smoke_eval); set before po_jepa.datasets is imported (it reads the environment once)
    for name in ("PO_JEPA_SCENE_TRAIN_COUNTS", "PO_JEPA_SMOKE_EVAL_COUNT", "PO_JEPA_MIXTURE", "PO_JEPA_FEATURES_ROOT"):
        os.environ.pop(name, None)
    sys.path.insert(0, str(ROOT/"src"))
    from po_jepa.physlaw import textbook
    if args.train_count is not None and args.system not in textbook.MULTI_SCENE:
        os.environ["PO_JEPA_SCENE_TRAIN_COUNTS"] = f"{args.system}={args.train_count}"
    if args.eval_count is not None:
        os.environ["PO_JEPA_SMOKE_EVAL_COUNT"] = str(args.eval_count)
    sys.path.insert(0, str(ROOT/"src"))
    import numpy as np
    import torch
    from po_jepa import datasets, encoders, simulation, systems, timing, variants, vjepa
    from po_jepa.runtime import cache, space_cache

    spec = datasets.active()
    if args.system in textbook.MULTI_SCENE and datasets.multi_scene(spec):
        # P2-fix1 (finalize inventory rule): the training inventory is the generator-order prefix train_ids(N), a superset of
        # every per-scene training set; validation / test are the per-scene lists (training readers pick the exact subset)
        spec = datasets.apply_encode_prefix(args.train_count)
    elif args.train_count is not None and args.system in textbook.MULTI_SCENE:
        raise SystemExit("--train-count is only for the v1.4 registered datasets")
    timed = spec.knobs.changes_timing()              # S25d：时间采样测试集
    frames_per_trajectory = spec.knobs.horizon*spec.knobs.fps//4+1   # S25c：33 帧；长时程 65、129 帧（整条都存）；S25d：17/33/65/129
    # CTX32：登记上下文数据集（规律审计系统的 horizon=64 和 v1.3/v1.4 日程的主场景，datasets.registered_context）训练、验证、
    # 测试都用 65 帧缓存，三段都能编（V14-integ-fix1：spec=4 的 horizon=64 是 v1.4 的登记时间协议，不是长时程测试集）
    if spec.knobs.horizon != systems.TICKS and _splits(args.splits) != ("test",) and not datasets.registered_context(spec):
        # S25c：长时程测试集只用来评测（tools/long_rollout.py），只编码测试段；训练和验证仍用 33 帧的主实验缓存
        raise SystemExit(f"horizon={spec.knobs.horizon} 是长时程测试集：只能 --splits test（只用来评测，见 tools/long_rollout.py）")
    if timed and spec.knobs.horizon != systems.TICKS:
        raise SystemExit(f"{spec.scene}：时间采样调节项（fps/jitter/exposure/switch_offset）只接 horizon=32（长时程加时间采样没接）")
    if timed and _splits(args.splits) != ("test",):
        # S25d：时间采样测试集只用来评测（tools/timing_eval.py），只编码测试段；模型在 4 fps 的基础场景上训练
        raise SystemExit(f"{spec.scene} 带时间采样调节项：只能 --splits test（只用来评测，见 tools/timing_eval.py）")
    spaced = spec.knobs.changes_space()              # S25e：空间采样测试集
    if spaced and timed:
        raise SystemExit(f"{spec.scene}：空间采样调节项（resolution/zoom/pan/drift）不能和时间采样调节项一起编码（两者组合没接）")
    if spaced and spec.knobs.horizon != systems.TICKS:
        raise SystemExit(f"{spec.scene}：空间采样调节项（resolution/zoom/pan/drift）只接 horizon=32（长时程加空间采样没接）")
    if spaced and _splits(args.splits) != ("test",):
        # S25e：空间采样测试集只用来评测（tools/space_eval.py），只编码测试段；模型在 256、相机不动的基础场景上训练
        raise SystemExit(f"{spec.scene} 带空间采样调节项：只能 --splits test（只用来评测，见 tools/space_eval.py）")
    resolution = spec.knobs.resolution
    paired = spec.knobs.tubelet == "pair"            # S25b：两帧编码（variants.validate 保证只有二阶场景；S25b3 起可带时间或空间采样）
    out = args.output.resolve()

    if args.mode == "finalize":
        return finalize(out, spec, cache, _splits(args.splits), variants)
    # DATA8K1-fix3（Codex DATA8K1-fix2 第 3 条）：扩训练集的 encode 和 reuse 一样先核 2000 条的训练，训练没完成或失败时
    # run_jobs 把同段的 reuse 和 encode 一起拦下（都带 --training-run），不白编 6000 条
    needs = args.mode == "reuse" or (args.mode == "encode" and spec.base is not None)
    if (args.source is not None) != needs or bool(args.training_runs) != needs:
        raise SystemExit("--from、--training-run 只用于 reuse 和扩训练集的 encode，这两种都要给（2000 条的特征目录、用它训练完的任务目录）")
    if args.mode == "reuse" or spec.base is not None:
        # DATA8K：扩训练集只接 33 帧、单帧编码、原生 256 的主实验缓存（训练用的那种）
        if spec.base is None:
            raise SystemExit(f"reuse 只用于扩训练集（--trajectories {', '.join(map(str, datasets.EXTENDED))}），{spec.tag} 不是")
        if timed or spaced or paired or spec.knobs.horizon != systems.TICKS or _splits(args.splits) != ("train", "validation", "test"):
            raise SystemExit(f"{spec.tag}：扩训练集只接 33 帧、单帧编码、不带时间或空间采样的主实验缓存，三个划分都要")
    if needs:
        evidence = base_evidence(args.source.resolve(), spec.base, cache, [t.resolve() for t in args.training_runs])
    if args.mode == "reuse":
        index, _, total = args.shard.partition("/")
        return reuse(out, args.source.resolve(), spec, int(index), int(total), cache, simulation, systems, np, vjepa, evidence)
    if paired:
        from po_jepa import tubelet_probe

    if args.batch < 1:
        raise SystemExit(f"--batch 必须是正整数：{args.batch}")
    if spec.knobs.horizon != systems.TICKS and args.batch != 33:
        # S25c 修改（Codex 审核）：长时程前 33 帧要和主实验缓存同一批编码（见文件头）；在建输出目录之前拒绝
        raise SystemExit(f"horizon={spec.knobs.horizon} 是长时程测试集：只能 --batch 33（前 33 帧要和主实验缓存同一批编码）")
    index, _, total = args.shard.partition("/")
    index, total = int(index), int(total)
    if not 0 <= index < total:
        raise SystemExit("--shard 必须是 i/n 且 0 <= i < n")
    out.mkdir(parents=True, exist_ok=True)
    system = systems.get()
    dtype = {"float16": np.float16, "float32": np.float32}[args.dtype]
    device = torch.device(args.device)

    if args.fake_encoder:
        from po_jepa import native_encoder
        encoder = (native_encoder.fake_clip_encoder() if spaced and paired else native_encoder.fake_encoder() if spaced else
                   tubelet_probe.fake_tubelet_encoder() if paired else _fake_encoder(torch))
        load_report, role = dict(sha256=None, encoder_key=None, strict=None,
                                   missing_keys=[], unexpected_keys=[]), "synthetic_development_only"
    else:
        if args.upstream_root is None or args.checkpoint is None:
            raise SystemExit("encode 需要 --upstream-root（vjepa2 仓库，提交 %s）和 --checkpoint（%s 的权重，%s）"
                             % (vjepa.UPSTREAM_COMMIT, spec.knobs.encoder, encoders.identity(spec.knobs.encoder).publication))
        # ENC21：编码器跟数据集的 encoder 调节项走（默认 vjepa2，构建加载和以前逐字相同；vjepa21 见 po_jepa/vjepa21.py）
        loaded = encoders.load_frozen(spec.knobs.encoder, upstream_root=args.upstream_root, checkpoint=args.checkpoint)
        if loaded.report.sha256 != encoders.checkpoint_sha256(spec):
            raise ValueError(f"loaded encoder SHA {loaded.report.sha256} is not the {spec.knobs.encoder} checkpoint")
        # S25e：原生分辨率（[B,3,R,R] → [B,(R/16)²,1408]）；S25b：两帧 tubelet（S22 探针用的、测过的那个类）；S25b3：两者一起
        encoder = encoders.frozen_encoder(loaded, device=device, pair=paired, resolution=resolution if spaced else None)
        load_report = encoders.load_report_record(loaded)
        role = "real_frozen_encoder"

    generator_sources = {name: cache.file_sha(ROOT/name) for name in _generator_source_names(spec, variants)}
    environment = dict(python=sys.version.split()[0], torch=torch.__version__, cuda_runtime=torch.version.cuda,
                       numpy=np.__version__, platform=platform.platform(), encoder_device=str(device),
                       device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                       # TT2：tabletop 的画面由 MuJoCo 渲染，像素随 MuJoCo 版本和 OpenGL 后端（NVIDIA EGL、Mesa、Windows WGL）差末位，记下来
                       **(_mujoco_record() if spec.system == variants.TABLETOP else {}))
    wanted = _splits(args.splits)
    # TT8：带 pairs 的 tabletop 数据集，训练段还有分支编号（DatasetSpec.trajectory_ids）；D5：子集只有三段的编号
    ids = [t for t in spec.trajectory_ids() if t % total == index and spec.split_for(t) in wanted]
    if spec.base is not None:
        # DATA8K：前 base_count 条只能来自 reuse（和 2000 条的模型同一份特征），这里只编新加的训练轨迹
        ids = [t for t in ids if t >= spec.base.count]
    started = time.perf_counter(); done = 0
    for tid in ids:
        folder = out/f"{tid:04d}"
        if (folder/"COMPLETE.json").exists():
            if spec.system == variants.TABLETOP:
                # TT3-fix1（Codex TT3 #2）：tabletop 的物理随 tabletop.py 变（TT3 改了 tick 和推杆），同一目录里旧版本生成器编的
                # 轨迹不能跳过了事，否则新旧物理混在一个数据集里
                old = json.loads((folder/"manifest.json").read_bytes())["generation"]["generator_source_sha256"]
                if old.get(TABLETOP_SOURCE) != generator_sources[TABLETOP_SOURCE]:
                    raise SystemExit(f"轨迹 {tid}：{out} 里已有的特征是另一版 tabletop.py 生成的（SHA "
                                     f"{str(old.get(TABLETOP_SOURCE))[:12]}，现在 {generator_sources[TABLETOP_SOURCE][:12]}）；"
                                     "换一个输出目录，或者先移走旧特征")
            if _law_v14(spec, variants) or _main_v14(spec):
                # V14-integ：v1.4 生成器（模型、排程、验收）改过的旧轨迹不能跳过，否则新旧数据混在一个数据集里
                old = json.loads((folder/"manifest.json").read_bytes())["generation"]["generator_source_sha256"]
                # V14-integ-fix1（Codex P2-3）：比全部生成源码（systems.py、simulation.py、variants.py 等），不只 physlaw
                changed = sorted({f for f in generator_sources if old.get(f) != generator_sources[f]} | (set(old)-set(generator_sources)))
                if changed:
                    raise SystemExit(f"轨迹 {tid}：{out} 里已有的特征是另一版 v1.4 生成器生成的（{changed} 的 SHA 不同）；"
                                     "换一个输出目录，或者先移走旧特征")
            if SCHEDULE_SOURCE in generator_sources and not _law_v14(spec, variants) and not _main_v14(spec):
                # DSET3-fix1（Codex DSET3 P2-1）：动作生成器改过的旧轨迹不能跳过，否则新旧动作日程混在一个数据集里
                old_gen = json.loads((folder/"manifest.json").read_bytes())["generation"]
                old = old_gen["generator_source_sha256"]
                if old.get(SCHEDULE_SOURCE) != generator_sources[SCHEDULE_SOURCE]:
                    raise SystemExit(f"轨迹 {tid}：{out} 里已有的特征是另一版 physlaw/schedule.py 生成的（SHA "
                                     f"{str(old.get(SCHEDULE_SOURCE))[:12]}，现在 {generator_sources[SCHEDULE_SOURCE][:12]}）；"
                                     "换一个输出目录，或者先移走旧特征")
                if old_gen.get("v13_choices") != dict(variants.V13_CHOICES):
                    # DSET3-fix2（Codex DSET3-fix1 P2-1）：S8 决定开关换过选项，参数区间不同，不能混在一个目录里
                    raise SystemExit(f"轨迹 {tid}：{out} 里已有的特征是另一组 S8 决定选项生成的（{old_gen.get('v13_choices')}，"
                                     f"现在 {dict(variants.V13_CHOICES)}）；换一个输出目录，或者先移走旧特征")
            continue
        if folder.exists():
            shutil.rmtree(folder)       # 上次中断留下的半成品
        folder.mkdir()
        prev_frames = None
        if paired and timed:
            # S25b3：第 k 个 tubelet =（t_k − 1 tick 的画面, 第 k 帧）；画面和状态与不带 tubelet=pair 时的 frames() 逐位相同
            states, prev_frames, frames = timing.pair_frames(system, tid)
            if prev_frames.shape != frames.shape:
                raise ValueError(f"trajectory {tid}: {prev_frames.shape[0]} previous frames for {frames.shape[0]} frames")
            clip_frames = frames
        elif paired:
            # S25b：多 t = −1 一帧在最前（下标 f = tick f−1）；送编码器的是全部帧，存下来的状态和逐帧来源只记 tick 0…H（同 dup）
            # S25b3 空间采样：帧都在整 tick 上，frames_with_prev 的上一帧就是 1 tick 前的画面（R×R，按各自时刻的相机画）
            states, clip_frames = system.frames_with_prev(tid)
            if clip_frames.shape[0] != frames_per_trajectory+1 or states.shape[0] != frames_per_trajectory+1:
                raise ValueError(f"trajectory {tid}: {clip_frames.shape[0]} frames with prev, expected {frames_per_trajectory+1}")
            states, frames = states[1:], clip_frames[1:]
        else:
            states, frames = system.frames(tid)
            clip_frames = frames
        if frames.shape[0] != frames_per_trajectory:
            raise ValueError(f"trajectory {tid}: {frames.shape[0]} frames, expected {frames_per_trajectory}")
        # S25d：每帧的实际时刻（tick）；不带时间采样时就是 0…H
        ticks = timing.frame_times(tid) if timed else np.arange(frames_per_trajectory, dtype=np.float64)
        if spaced and frames.shape[1:] != (resolution, resolution, 3):
            raise ValueError(f"trajectory {tid}: frames {frames.shape[1:]}, expected {resolution}x{resolution}")
        raw = _encode_trajectory(encoder, clip_frames, tid, simulation, cache, torch, np, args.batch, args.fake_encoder,
                                 ticks if timed and not paired else None, resolution if spaced else None, pair=paired, prev=prev_frames)
        if raw.shape[0] != frames_per_trajectory:
            raise ValueError(f"trajectory {tid}: {raw.shape[0]} encoded frames, expected {frames_per_trajectory}")
        stored = raw.astype(dtype)
        if not np.isfinite(stored).all():
            raise ValueError(f"trajectory {tid}: features overflow {args.dtype}")
        rounding = float(np.abs(stored.astype(np.float64)-raw).max()/max(np.abs(raw).max(), 1e-12))
        np.save(folder/"raw_z.npy", stored, allow_pickle=False)
        np.save(folder/"states.npy", states, allow_pickle=False)
        controls = systems.commanded_controls(tid)
        manifest = dict(
            schema_version=cache.V7_SCHEMA, status="complete", system=spec.system, dataset_count=spec.count,
            **({"variant": spec.variant} if spec.variant else {}),
            **({"id_space": spec.id_space} if spec.id_space is not None else {}),   # D5：子集记编号空间，普通数据集的 manifest 逐字节不变
            trajectory_id=tid, split=spec.split_for(tid), shape=list(stored.shape), dtype=args.dtype,
            feature_file="raw_z.npy", feature_sha256=cache.file_sha(folder/"raw_z.npy"),
            states_file="states.npy", states_sha256=cache.file_sha(folder/"states.npy"),
            grid=[resolution//16]*2 if spaced else [16, 16], token_order="row_major", observation_variant="canonical",
            preprocess_sha256=space_cache.preprocess_sha256(resolution) if spaced else cache.v7_preprocess_sha256(),
            controls=_controls_record(controls, systems),
            frames=([dict(frame=k, time_ticks=float(ticks[k]), time_seconds=float(ticks[k])*.25,
                          image_sha256=hashlib.sha256(frames[k].tobytes()).hexdigest()) for k in range(frames_per_trajectory)]
                    if timed else
                    [dict(tick=t, time_seconds=t*.25, image_sha256=hashlib.sha256(frames[t].tobytes()).hexdigest())
                     for t in range(frames_per_trajectory)]),
            # TT3-fix2（Codex TT3 #1 的改法）：上面的 time_seconds（含 tubelet 记录里的）是所有 v7 场景共用的模型时钟，一个 tick
            # 记 0.25 s，被锁定的 runtime/cache.py 按它核帧、换算动作段；tabletop 的真实物理时长另记在这里（0.125 s/tick，4 s/条）
            **({"physical_tick_seconds": systems.control_period(spec.system), "clock_note": TABLETOP_CLOCK_NOTE}
               if spec.system == variants.TABLETOP else {}),
            # TT6（Jerry 2026-12-17 16:03 UTC 生成后验收）：这条轨迹用的是第几次抽样（0 = 第一次就通过）和各随机流的种子
            **({"tabletop_acceptance": _tabletop_acceptance_record(tid, spec.knobs.family or "train")}
               if spec.system == variants.TABLETOP else {}),
            **({"timing": dict(fps=spec.knobs.fps, jitter=spec.knobs.jitter, exposure=spec.knobs.exposure,
                               switch_offset=spec.knobs.switch_offset)} if timed else {}),
            **({"space": space_cache.space_record(spec)} if spaced else {}),
            **({"tubelet": variants.timed_tubelet_record(
                    [dict(frame=k, time_ticks=float(ticks[k])-1., time_seconds=(float(ticks[k])-1.)*.25,
                          image_sha256=hashlib.sha256(prev_frames[k].tobytes()).hexdigest()) for k in range(frames_per_trajectory)])}
               if paired and timed else
               {"tubelet": variants.tubelet_record(hashlib.sha256(clip_frames[0].tobytes()).hexdigest())} if paired else {}),
            feature_stats=dict(max_abs=float(np.abs(raw).max()), relative_rounding_error=rounding),
            rng=dict(seed_entropy=simulation.seed_entropy(tid, 0), preprocess_seed=simulation.preprocess_seed(tid)),
            generation=dict(evidence_role=role, encoder_checkpoint_sha256=None if args.fake_encoder else encoders.checkpoint_sha256(spec),
                            encoder_load_report=load_report, upstream_commit=vjepa.UPSTREAM_COMMIT,
                            preprocess=space_cache.preprocess_record(resolution) if spaced else cache._v7_preprocess_record(),
                            generator_source_sha256=generator_sources,
                            # DSET3-fix2（Codex DSET3-fix1 P2-1）：S8 决定开关（V13_CHOICES）换数据区间但不换数据串，记下来
                            **({"v13_choices": dict(variants.V13_CHOICES)}
                               if SCHEDULE_SOURCE in generator_sources and not _main_v14(spec) else {}),
                            environment=environment,
                            preprocess_rule="reset_same_trajectory_generator_state_before_each_single_frame",
                            # S25-fix3（Codex 复审 S25-fix1 的 P3-2）：每次送进编码器的帧数。分批会改浮点结果，
                            # 记下来才能从产物核“长时程前 33 帧与主实验缓存同一批”（主实验 33 帧、--batch ≥ 33 时是一批）
                            encode_batch=args.batch))
        cache._write_json(folder/"manifest.json", manifest)
        cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))
        done += 1
        if done % 20 == 0 or done == 1:
            rate = (time.perf_counter()-started)/done
            left = sum(1 for t in ids if not (out/f"{t:04d}"/"COMPLETE.json").exists())
            print(f"[{spec.tag} shard {index}/{total}] 已编码 {done} 条，约 {rate:.1f} s/条，本分片剩余 {left} 条", flush=True)
    print(f"[{spec.tag} shard {index}/{total}] 完成", flush=True)


def _tabletop_acceptance_record(tid: int, family: str) -> dict:
    """TT6：生成后验收的逐条记录。attempt 是 tabletop.accepted_attempt（tabletop.py 里的表，表外现算）；各随机流的 entropy
    按 tabletop.retry_entropy；判据常数照抄 tabletop 的 ACCEPT_*。缓存键就是 tabletop.py 的 SHA（表在文件里）。
    TT7：分支编号（成对样本）的环境是母轨迹的，流熵按母轨迹号记，另加 branch（tabletop.pair_record：分叉 tick、分支 attempt、
    计划流和分支动作流的熵、占比、被丢处理）；母轨迹记 paired（有没有分支）。"""
    from po_jepa import tabletop
    attempt = tabletop.accepted_attempt(tid, family)
    source = tabletop.parent_of(tid) if tabletop.is_branch_id(tid) else tid
    lo, hi = tabletop.ACCEPT_COVERAGE.get(family, (0, 0))
    record = dict(family=family, attempt=attempt, retry_tag=tabletop.RETRY_TAG,
                  stream_entropy={str(k): tabletop.retry_entropy(source, k, attempt) for k in
                                  (tabletop.STREAM_LAYOUT, tabletop.STREAM_ACTIONS, tabletop.STREAM_PHYSICS,
                                   tabletop.STREAM_APPEARANCE, tabletop.STREAM_EXTRA)},
                  line_px=tabletop.accept_line_px(), after_ticks=tabletop.ACCEPT_AFTER, readout="pusher_" + tabletop.ACCEPT_READOUT,
                  from_table=lo <= source < hi)
    if tabletop.is_branch_id(tid):
        record["branch"] = tabletop.pair_record(source)
    else:
        record["paired"] = tabletop.is_paired(tid, family)
    return record


def _mujoco_record():
    """TT2：tabletop 画面的渲染环境（MuJoCo 版本、MUJOCO_GL、OpenGL 渲染器字符串）。"""
    from po_jepa import tabletop      # 先导入它：无头 Linux 上它在 mujoco 导入前设 MUJOCO_GL=egl（mujoco 导入时就选定后端）
    import mujoco
    renderer = None
    try:
        scene = tabletop.Scene(tabletop.sample_env(0))
        r = tabletop.Renderer(scene)
        try:
            from OpenGL import GL
            renderer = GL.glGetString(GL.GL_RENDERER)
            renderer = renderer.decode() if isinstance(renderer, bytes) else renderer
        finally:
            r.close()
    except Exception as error:      # 读不到渲染器字符串不挡编码，记下原因
        renderer = f"unavailable: {type(error).__name__}: {error}"
    return dict(mujoco=mujoco.__version__, mujoco_gl=os.environ.get("MUJOCO_GL"), gl_renderer=renderer)


def _source_metadata(source, base, cache):
    """reuse 的源：base 数据集（同系统、同调节项、2000 条）完整编码并 finalize 过的特征目录。
    返回 (report 的 SHA, {编号: report 登记的 manifest SHA})；reuse 逐条要求源 manifest 现在的 SHA 等于登记的（Codex F1）。"""
    report_path, complete_path = source/"report.json", source/"COMPLETE.json"
    if not report_path.exists() or not complete_path.exists():
        raise SystemExit(f"{source} 不是 finalize 过的特征目录（没有 report.json/COMPLETE.json）")
    digest = cache.file_sha(report_path)
    report = json.loads(report_path.read_bytes())
    if (json.loads(complete_path.read_bytes()).get("report_sha256") != digest or report.get("status") != "passed"
            or report.get("mode") != "encode_v7" or report.get("system") != base.system
            or report.get("dataset_count") != base.count or report.get("variant", "") != base.variant
            or "splits_encoded" in report or report.get("evidence_roles") != ["real_frozen_encoder"]):
        raise SystemExit(f"{source} 不是 {base.tag} 三个划分都编好的真实编码器特征（report.json 不符）")
    if sorted(r["trajectory_id"] for r in report["records"]) != list(range(base.count)):
        raise SystemExit(f"{source} 的 report.json 没有列全 {base.count} 条")
    return digest, {r["trajectory_id"]: r["manifest_sha256"] for r in report["records"]}


def _read_complete(folder, cache, what):
    """folder/report.json 和 folder/COMPLETE.json：COMPLETE 登记的 report SHA 必须等于 report 现在的 SHA。返回 report。"""
    report_path, complete_path = folder/"report.json", folder/"COMPLETE.json"
    if not report_path.exists() or not complete_path.exists():
        raise SystemExit(f"{what}：{folder} 没有 report.json 和 COMPLETE.json")
    if json.loads(complete_path.read_bytes()).get("report_sha256") != cache.file_sha(report_path):
        raise SystemExit(f"{what}：{folder}/report.json 和 COMPLETE.json 登记的 SHA 不符（报告在完成后被改过）")
    return json.loads(report_path.read_bytes())


def _job_folder(path):
    """run.py 的输出目录（--output）或其下的 run/job、job、run：有 job.json 的那一层。"""
    path = Path(path).resolve()
    for sub in ("run/job", "job", "run", "."):
        if (path/sub/"job.json").exists():
            return path/sub
    raise SystemExit(f"{path} 不是训练完的 run.py run 任务目录（找不到 job.json）")


def _trained_root(folder, meta, base):
    """这个任务的训练实际在哪：自己的 training/<条件>/ 完成了就是它；没有（续训任务开始时旧训练已经完成，v7jobs.run_job
    直接用旧目录的训练再评测，Codex DATA8K1-fix2 第 2 条）就沿 job.json 的 resume_from 往回找，最多 8 层（同
    v7jobs._linked_training_root）。每一层的条件、种子、数据集和预登记都要和这个任务相同；只评测的 training_run 不跟。"""
    condition, seed, registration = meta["condition"], meta.get("seed"), json.loads((folder/"preregistration.json").read_bytes())
    for _ in range(9):
        root = folder/"training"/condition
        if (root/"COMPLETE.json").exists() or not meta.get("resume_from"):
            return root
        folder = _job_folder(meta["resume_from"])
        meta = json.loads((folder/"job.json").read_bytes())
        if (meta.get("condition") != condition or meta.get("seed") != seed or meta.get("dataset") != base.tag
                or meta.get("training_run")
                or json.loads((folder/"preregistration.json").read_bytes()) != registration):
            raise SystemExit(f"{folder}：续训链上的任务和 --training-run 不是同一条训练（条件、数据集或预登记不同）")
    raise SystemExit(f"{folder} 的 resume_from 链超过 8 层")


def _training_source(job, base, cache, report_sha, registered):
    """DATA8K1-fix2（Codex DATA8K1-fix1 第 1 条）：--training-run 是一条在 base 特征上真的训练完的 run.py run 任务，
    而且它实际训练用过的每一条轨迹都是源 report 现在登记的那份 manifest。

    任务目录（run/job、job、run、本身，和 plan_v7._job_env 同一顺序）：报告与 COMPLETE 相符；job.json 等于报告里的 job；
    条件不是 identity、不是只评测（job.training_run 为空）；数据集是 base；preflight 登记的特征 report SHA 等于源现在的。
    训练来源（不信报告的 preflight，那是这个任务开始时读到的；续训的任务开始时也会重读）：training/<条件>/ 的训练报告与
    COMPLETE 相符，updates/0001…N.json 恰好是 completed_updates 条，每条更新记下的特征集合（provenance.feature_manifest_sha256）
    在 source-collections/ 里、内容 SHA 等于文件名里的 SHA，集合的每一行都是训练段的轨迹、cache_manifest_sha256 等于
    源 report 登记的那条（续训把前缀的更新记录和集合原样复制进新目录，所以续训完成的目录也覆盖全部更新）。
    返回 (条件, 种子)。"""
    folder = _job_folder(job)
    report = _read_complete(folder, cache, f"--training-run {job}")
    meta = json.loads((folder/"job.json").read_bytes())
    condition = meta.get("condition")
    identity = (report.get("preflight") or {}).get("cache_identity") or {}
    if (report.get("job") != meta or "kind" in meta or meta.get("dataset") != base.tag or meta.get("training_run")
            or condition in (None, "identity") or identity.get("system") != base.system
            or identity.get("dataset_count") != base.count or identity.get("variant", "") != base.variant):
        raise SystemExit(f"{job} 不是在 {base.tag} 上训练模型的 run.py run 任务（job.json、条件、数据集或 preflight 不符；"
                         "identity 和只评测的 --training-run 任务不算）")
    if identity.get("encode_report_sha256") != report_sha:
        raise SystemExit(f"{job} 训练时用的特征 report SHA 是 {identity.get('encode_report_sha256')}，源现在是 {report_sha}："
                         "源特征在训练之后变过，不能复用")
    root = _trained_root(folder, meta, base)
    trained = _read_complete(root, cache, f"--training-run {job} 的训练")
    n = trained.get("completed_updates")
    # 文件名是 {步:04d}.json，10000 步起是五位数：按集合比、按数字顺序读（Codex DATA8K1-fix2 第 1 条，同 resume.verify_updates）
    names = [f"{k:04d}.json" for k in range(1, n+1)] if type(n) is int and n >= 1 else None
    if names is None or {p.name for p in (root/"updates").glob("*.json")} != set(names):
        raise SystemExit(f"{root}：更新记录不是 0001…{n}（训练没有完成或账本不全）")
    seen = set()
    for name in names:
        digest = (json.loads((root/"updates"/name).read_bytes()).get("provenance") or {}).get("feature_manifest_sha256")
        if digest in seen:
            continue
        path = root/"source-collections"/f"feature_windows-{digest}.json"
        if type(digest) is not str or not path.exists() or cache.file_sha(path) != digest:
            raise SystemExit(f"{root}/updates/{name}：登记的特征集合 {digest} 不在 source-collections/ 里或内容不符")
        rows = json.loads(path.read_bytes()).get("rows") or []
        for row in rows:
            tid = row.get("trajectory_id")
            if (row.get("split") != "train" or type(tid) is not int or not 0 <= tid < base.count
                    or base.split_for(tid) != "train" or row.get("cache_manifest_sha256") != registered.get(tid)):
                raise SystemExit(f"{root}/updates/{name}：训练用过的轨迹 {tid} 不是源 report 登记的那份训练特征"
                                 "（源特征在训练之后变过，或任务不是用这份特征训练的）")
        if not rows:
            raise SystemExit(f"{path} 是空集合")
        seen.add(digest)
    return condition, meta.get("seed")


def base_evidence(source, base, cache, training_runs):
    """源特征（finalize 过的 base 数据集）和用它训练完的任务（_training_source）都核过后返回 (源 report SHA, {编号: manifest SHA})。"""
    report_sha, registered = _source_metadata(source, base, cache)
    used = [_training_source(job, base, cache, report_sha, registered) for job in training_runs]
    if len(set(used)) != len(used):
        raise SystemExit(f"--training-run 里有重复的（条件、种子）：{used}")
    return report_sha, registered


def _check_encoder(m, cache, vjepa, tid, base):
    """源 manifest 的编码器、预处理身份（checkpoint、upstream、预处理、加载报告、形状、网格、观测变体）和 cache._read_v7_cache
    对这些字段的要求相同（Codex DATA8K1 第 4 点：不只看 role 字符串）。dtype、token_order 和数组本身的形状、有限性不在这里核：
    特征文件的 SHA 等于源 manifest 登记的，训练读缓存时 cache._read_v7_cache 照常全核。"""
    from po_jepa import encoders
    g = m.get("generation", {})
    r = g.get("encoder_load_report") or {}
    expected = encoders.checkpoint_sha256(base)       # ENC21：base 和扩训练集同一个调节项串，编码器相同
    if (g.get("evidence_role") != "real_frozen_encoder" or g.get("encoder_checkpoint_sha256") != expected
            or g.get("upstream_commit") != vjepa.UPSTREAM_COMMIT or g.get("preprocess") != cache._v7_preprocess_record()
            or m.get("preprocess_sha256") != cache.v7_preprocess_sha256() or r.get("sha256") != expected
            or r.get("encoder_key") != "target_encoder" or r.get("strict") is not True or r.get("missing_keys") or r.get("unexpected_keys")
            or m.get("shape") != [33, 256, 1408] or m.get("grid") != [16, 16] or m.get("observation_variant") != "canonical"):
        raise ValueError(f"trajectory {tid}: source manifest is not a {base.tag} trajectory of the real frozen encoder "
                         "(encoder/preprocess identity)")


def _source_manifest(src, tid, registered, cache):
    """源这一条：COMPLETE 与 manifest 相符，manifest 的 SHA 等于源 report 登记的（finalize 之后没有被单条重编）。"""
    manifest_sha = cache.file_sha(src/"manifest.json")
    if json.loads((src/"COMPLETE.json").read_bytes()).get("manifest_sha256") != manifest_sha:
        raise ValueError(f"trajectory {tid}: source manifest SHA mismatch")
    if manifest_sha != registered[tid]:
        raise ValueError(f"trajectory {tid}: source manifest differs from the one the source report.json registered "
                         "(re-encoded after finalize?)")
    return json.loads((src/"manifest.json").read_bytes())


def _link(src, dst, cache):
    """硬链接 src → dst（不占新磁盘）；跨文件系统或不允许硬链接时复制。返回 "hardlink" 或 "copy"。"""
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copyfile(src, dst)
        if cache.file_sha(dst) != cache.file_sha(src):
            raise ValueError(f"{dst}: copy differs from {src}")
        return "copy"


def reuse(out, source, spec, index, total, cache, simulation, systems, np, vjepa, evidence):
    """DATA8K：扩训练集的前 base.count 条从 base 数据集的特征复用（见文件头）。证据链（DATA8K1-fix1、-fix2）：每个
    --training-run 是在 base 上真的训练完的任务，它实际训练过的每条轨迹的 manifest SHA 等于源 report 现在登记的，登记的特征
    report SHA 等于源 report 现在的 SHA（_training_source）；源 manifest 现在的 SHA 等于源 report 登记的；特征、状态文件的
    SHA 等于 manifest 登记的；重新仿真渲染和 manifest 逐位相同。最后链接。已完成的目标重跑时同样重新绑定到当前的源。"""
    base = spec.base
    if not 0 <= index < total:
        raise SystemExit("--shard 必须是 i/n 且 0 <= i < n")
    if source == out:
        raise SystemExit("--from 和 --output 不能是同一个目录")
    report_sha, registered = evidence           # base_evidence：源和 --training-run 都已核过
    system = systems.get()
    sources = {name: cache.file_sha(ROOT/name) for name in
               ("src/po_jepa/simulation.py", "src/po_jepa/systems.py", "src/po_jepa/new_systems.py", "src/po_jepa/second_order.py",
                "src/po_jepa/variants.py", "src/po_jepa/datasets.py", "tools/encode_v7.py")}
    out.mkdir(parents=True, exist_ok=True)
    ids = [t for t in range(base.count) if t % total == index]
    done, kinds, started = 0, set(), time.perf_counter()
    for tid in ids:
        folder, src = out/f"{tid:04d}", source/f"{tid:04d}"
        if (folder/"COMPLETE.json").exists():
            # 已完成：重新绑定到当前的源（Codex DATA8K1 第 4 点、DATA8K1-fix1 第 2 条）：源这一条没变，目标 manifest 除了
            # dataset_count 和 reused_from 与源逐键相同，目标文件 SHA 等于源登记的
            m = _source_manifest(src, tid, registered, cache)
            done_sha = cache.file_sha(folder/"manifest.json")
            if json.loads((folder/"COMPLETE.json").read_bytes()).get("manifest_sha256") != done_sha:
                raise ValueError(f"trajectory {tid}: target manifest SHA mismatch")
            dm = json.loads((folder/"manifest.json").read_bytes())
            rf = dm.pop("reused_from", None) or {}
            if (rf.get("manifest_sha256") != registered[tid] or rf.get("report_sha256") != report_sha
                    or dm != dict(m, dataset_count=spec.count)
                    or cache.file_sha(folder/"raw_z.npy") != m["feature_sha256"]
                    or cache.file_sha(folder/"states.npy") != m["states_sha256"]):
                raise ValueError(f"trajectory {tid}: the completed target deviates from the current {base.tag} source "
                                 "(manifest or feature/state files differ); delete this target folder and rerun reuse")
            continue
        if folder.exists():
            shutil.rmtree(folder)       # 上次中断留下的半成品
        m = _source_manifest(src, tid, registered, cache)
        manifest_sha = registered[tid]
        if (m.get("schema_version") != cache.V7_SCHEMA or m.get("status") != "complete" or m.get("system") != base.system
                or m.get("dataset_count") != base.count or m.get("variant", "") != base.variant or m.get("trajectory_id") != tid
                or m.get("split") != base.split_for(tid) or m.get("split") != spec.split_for(tid)
                or m.get("feature_file") != "raw_z.npy" or m.get("states_file") != "states.npy" or "reused_from" in m):
            raise ValueError(f"trajectory {tid}: source manifest is not a {base.tag} trajectory {tid}")
        _check_encoder(m, cache, vjepa, tid, base)
        if cache.file_sha(src/"raw_z.npy") != m["feature_sha256"] or cache.file_sha(src/"states.npy") != m["states_sha256"]:
            raise ValueError(f"trajectory {tid}: source feature/state SHA mismatch")
        # 生成器逐位不变：重新仿真、渲染这一条，和源 manifest 记的每帧画面、状态、下达动作、随机种子比
        states, frames = system.frames(tid)
        if [hashlib.sha256(frames[t].tobytes()).hexdigest() for t in range(frames.shape[0])] != [f["image_sha256"] for f in m["frames"]]:
            raise ValueError(f"trajectory {tid}: re-rendered frames differ from {base.tag}")
        stored = np.load(src/"states.npy", allow_pickle=False)
        if stored.dtype != states.dtype or stored.shape != states.shape or stored.tobytes() != states.tobytes():   # 逐字节
            raise ValueError(f"trajectory {tid}: re-simulated states differ from {base.tag}")
        if m["controls"] != _controls_record(systems.commanded_controls(tid), systems):
            raise ValueError(f"trajectory {tid}: commanded controls differ from {base.tag}")
        if m["rng"] != dict(seed_entropy=simulation.seed_entropy(tid, 0), preprocess_seed=simulation.preprocess_seed(tid)):
            raise ValueError(f"trajectory {tid}: random seeds differ from {base.tag}")
        folder.mkdir()
        how = {_link(src/name, folder/name, cache) for name in ("raw_z.npy", "states.npy")}
        kinds |= how
        manifest = dict(m, dataset_count=spec.count,
                        reused_from=dict(dataset=base.tag, manifest_sha256=manifest_sha, report_sha256=report_sha,
                                         link=sorted(how), verified=["frames_image_sha256", "states", "controls", "rng",
                                                                     "feature_sha256", "states_sha256"],
                                         verifier_source_sha256=sources))
        cache._write_json(folder/"manifest.json", manifest)
        cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))
        done += 1
        if done % 100 == 0 or done == 1:
            print(f"[{spec.tag} reuse {index}/{total}] 已复用 {done} 条（{sorted(kinds)}），约 "
                  f"{(time.perf_counter()-started)/done:.2f} s/条", flush=True)
    print(f"[{spec.tag} reuse {index}/{total}] 完成：前 {base.count} 条里本分片的 {len(ids)} 条（这次新做 {done} 条）", flush=True)


def _controls_record(controls, systems):
    """manifest 的 controls：按 tick 的段（TrajectoryControls、LongControls）记 starts_ticks/ends_ticks；
    S25d switch_offset > 0 的 SubtickControls 记 starts_subticks/ends_subticks（1/4 tick 为单位，不当成 tick）。"""
    if isinstance(controls, systems.SubtickControls):
        return dict(starts_subticks=controls.starts_subticks.tolist(), ends_subticks=controls.ends_subticks.tolist(),
                    values=controls.values.tolist(), units="simulation_position_per_second")
    out = dict(starts_ticks=controls.starts_ticks.tolist(), ends_ticks=controls.ends_ticks.tolist(),
               values=controls.values.tolist(), units="simulation_position_per_second")
    if getattr(controls, "schedule", None) is not None:      # DSET3：v1.3 实验协议的记录（schedule=v13 / spec=3）
        out["schedule"] = controls.schedule
    return out


def _encode_trajectory(encoder, frames, tid, simulation, cache, torch, np, batch, fake, ticks=None, resolution=None, pair=False,
                       prev=None):
    """按 v3 规则：每帧前把同一条轨迹的预处理 generator 重置到同一初始状态，再单帧预处理并编码。
    ticks：每帧的时刻（tick，S25d 时间采样时不是 0…L−1）；编码器只把它当元数据（vjepa._encode 不用它算特征）。
    resolution：S25e 空间采样时的原生分辨率 R（预处理输出 R×R，native_encoder.preprocess_native）；None = v7 的 256。
    pair（S25b）：frames 是 L+1 帧（按时间顺序，相邻两帧相隔 1 tick），第 k 个输出 = tubelet(第 k 帧, 第 k+1 帧)，
    k = 0…L−1，返回 [L,256,1408]；encoder 是 tubelet_probe.FrozenClipEncoder（fake 时是 fake_tubelet_encoder）。
    分批按 tubelet 计：第 s…s+batch−1 个 tubelet 一批。
    S25b3：pair 时 resolution 可以给（空间采样，按原生分辨率预处理，encoder 是 native_encoder.NativeClipEncoder）；
    prev（时间采样）：frames 是 L 帧、prev 是对应的 L 张前一帧（t_k − 1 tick 的画面），第 k 个输出 = tubelet(prev[k], frames[k])。
    pair 时不收 ticks：两帧编码器只看两张图（时刻不进特征）。"""
    rgb = torch.from_numpy(frames)
    if prev is not None and not pair:
        raise ValueError("prev（前一帧）只用于两帧编码")
    if pair:
        if ticks is not None:
            raise ValueError("两帧编码不收帧时刻（编码器只看两张图）")
        if prev is None and rgb.shape[0] < 2:
            raise ValueError("两帧编码至少要 2 帧（前一帧在最前）")
        if prev is not None and (prev.shape != frames.shape or prev.dtype != frames.dtype):
            raise ValueError("前一帧要与画面一一对应（同形状、同 dtype）")
    if fake:
        x = rgb.permute(0, 3, 1, 2).float()/255.
        if pair and prev is not None:
            p = torch.from_numpy(prev).permute(0, 3, 1, 2).float()/255.
            return encoder(torch.stack((p, x), 2)).numpy().astype(np.float64)
        if pair:
            return encoder(torch.stack((x[:-1], x[1:]), 2)).numpy().astype(np.float64)
        return encoder(x).numpy().astype(np.float64)
    from po_jepa import vjepa
    seed = simulation.preprocess_seed(tid)

    def preprocess(images):
        pre = []
        for t in range(images.shape[0]):
            g = torch.Generator(device="cpu").manual_seed(seed)
            if resolution is None:
                pre.append(vjepa.preprocess_rgb(images[t:t+1], spec=cache.preprocess_spec(), generator=g))
            else:
                from po_jepa import native_encoder
                pre.append(native_encoder.preprocess_native(images[t:t+1], resolution=resolution, spec=cache.preprocess_spec(),
                                                            generator=g))
        return torch.cat(pre)

    pre = preprocess(rgb)
    out = []
    if pair:
        # 前一帧、后一帧各自的预处理图（每张图前都重置同一个 generator，所以裁剪相同）
        before, after = (preprocess(torch.from_numpy(prev)), pre) if prev is not None else (pre[:-1], pre[1:])
        for s in range(0, after.shape[0], batch):
            e = min(s+batch, after.shape[0])
            out.append(encoder.encode_clip(before[s:e], after[s:e]).cpu().double())
        return torch.cat(out).numpy()
    for s in range(0, pre.shape[0], batch):
        chunk = pre[s:s+batch]
        times = (torch.arange(s, s+chunk.shape[0], dtype=torch.float64) if ticks is None
                 else torch.tensor(ticks[s:s+chunk.shape[0]], dtype=torch.float64))*.25
        out.append(encoder.encode_target(chunk, target_time_seconds=times).raw_z.cpu().double())
    return torch.cat(out).numpy()


def _fake_encoder(torch):
    """确定性随机 16×16 patch 投影（仅流程测试）：[L,3,256,256] → [L,256,1408]。"""
    g = torch.Generator().manual_seed(0)
    weight = torch.randn(3*16*16, 1408, generator=g)/16.
    def encode(x):
        patches = x.unfold(2, 16, 16).unfold(3, 16, 16)              # L,3,16,16,16,16
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 256, -1)
        return torch.nn.functional.layer_norm(patches@weight, (1408,))
    return encode


TABLETOP_SOURCE = "src/po_jepa/tabletop.py"     # TT3-fix1：tabletop 的生成器版本 = 这个文件的 SHA
# V14-integ：规律审计系统 spec=4（数据规格 v1.4）的生成器 = 这些文件（模型、v1.4 排程、生成后验收、窗口口径、教材目录、渲染）
LAW_V14_SOURCES = tuple(f"src/po_jepa/physlaw/{n}.py" for n in (
    "core", "schedule", "learnability", "v14_dataset", "time_index", "textbook", "experiments", "mechanics", "collisions",
    "textbook_m2", "textbook_scenes", "contact_audit", "render", "rotation_scenes"))


def _law_v14(spec, variants) -> bool:
    """V14-integ：这个数据集是不是规律审计系统的 v1.4 数据集串（spec=4）。"""
    from po_jepa.physlaw import core as law
    return spec.system in variants.LAW_SYSTEMS and spec.knobs.spec == law.V14_SPEC
GENERATOR_BASE_SOURCES = ("src/po_jepa/simulation.py", "src/po_jepa/systems.py", "src/po_jepa/new_systems.py",
                          "src/po_jepa/second_order.py", "src/po_jepa/variants.py", "src/po_jepa/vjepa.py",
                          "src/po_jepa/datasets.py", "tools/encode_v7.py")


def _generator_source_names(spec, variants) -> tuple:
    """生成器源码清单（进 manifest 的 generator_source_sha256）。V14-integ-dyn（Codex V14-integ-dyn P2-1）：encode、resume 和
    finalize 共用这一份，finalize 要求记录里这些键一个不少，配置相关的（时间/空间采样、pair、编码器、tabletop、v13/v14 排程）都在内。"""
    from po_jepa import encoders
    timed, spaced, paired = spec.knobs.changes_timing(), spec.knobs.changes_space(), spec.knobs.tubelet == "pair"
    names = (GENERATOR_BASE_SOURCES+(("src/po_jepa/timing.py",) if timed else ())
             +(("src/po_jepa/timing.py", "src/po_jepa/camera.py", "src/po_jepa/native_encoder.py") if spaced else ())
             +(("src/po_jepa/tubelet_probe.py",) if paired else ())
             +encoders.generator_sources(spec.knobs.encoder)
             +((TABLETOP_SOURCE,) if spec.system == variants.TABLETOP else ())
             # DSET3-fix1（Codex DSET3 P2-1）：schedule=v13 的下达动作由 physlaw/schedule.py 生成，要进生成器哈希
             +((SCHEDULE_SOURCE,) if getattr(spec.knobs, "schedule", None) == "v13" else ())
             # V14-integ：规律审计系统的 spec=4（v1.4）数据由 physlaw 的模型、v1.4 排程和生成后验收生成，这些文件都进生成器哈希
             +(LAW_V14_SOURCES if _law_v14(spec, variants) else ())
             # V14-integ-dyn：主场景 schedule=v14 的数据由 v1.4 排程、生成后验收和 v14_scenes 生成
             +(MAIN_V14_SOURCES if _main_v14(spec) else ()))
    return tuple(dict.fromkeys(names))


def _v14_check(tid: int, controls: dict, spec, variants) -> dict:
    """V14-integ-fix1（Codex V14-integ-law P2-4）：finalize 对一条 spec=4 轨迹的 controls.schedule 逐项核：版本 v14、spec 4、判据与
    当前代码相同；attempt 是 [0, max_attempts) 的整数，被丢的次数等于 attempt、编号 0..attempt-1 连续；计数是非负整数；
    排程记录的段数、自然终点、截断标记与 controls 的段一致，段首尾相接盖满 [0, 64)。→ acceptance 记录。"""
    # V14-integ-dyn：主场景 schedule=v14 走同一套核对，只是表头是 knob "schedule=v14" 而不是 spec 4，判据取 v14_scenes 的
    from po_jepa.physlaw import core as law, schedule as sched_mod
    rec = controls.get("schedule")
    bad = lambda why: ValueError(f"trajectory {tid}: 生成后验收 / v1.4 排程记录不合格（{why}）")
    if _law_v14(spec, variants):
        if not isinstance(rec, dict) or rec.get("version") != "v14" or rec.get("spec") != law.V14_SPEC:
            raise bad("version 要是 v14、spec 要是 4")
    elif not isinstance(rec, dict) or rec.get("version") != "v14" or rec.get("knob") != "schedule=v14":
        raise bad("version 要是 v14、knob 要是 schedule=v14")
    acc = rec.get("acceptance")
    rule = _v14_rule(spec, variants)
    if not isinstance(acc, dict) or acc.get("rule") != rule:
        raise bad("acceptance 缺失或判据与当前代码不一致")
    a = acc.get("attempt")
    if type(a) is not int or not 0 <= a < rule["max_attempts"]:
        raise bad(f"attempt {a!r} 不在 [0, {rule['max_attempts']})")
    rej = acc.get("rejected")
    if not isinstance(rej, list) or [x.get("attempt") if isinstance(x, dict) else None for x in rej] != list(range(a)):
        raise bad("被丢的各次要正好是第 0..attempt-1 次")
    for k in ("cut_fail", "n_full", "n_cut"):
        if type(acc.get(k)) is not int or acc[k] < 0:
            raise bad(f"{k} 要是非负整数")
    s, e = controls.get("starts_ticks"), controls.get("ends_ticks")
    n = len(s or [])
    if (not n or len(e) != n or len(controls.get("values", [])) != n or s[0] != 0 or e[-1] != sched_mod.HORIZON
            or any(e[i] != s[i+1] for i in range(n-1)) or any(e[i] <= s[i] for i in range(n))):
        raise bad("controls 的段要首尾相接盖满 [0, 64)")
    for k in ("phases", "natural_ends", "tiers", "truncated"):
        if not isinstance(rec.get(k), list) or len(rec[k]) != n:
            raise bad(f"排程记录的 {k} 段数和 controls 不一致")
    if any(ne < en or tr != (ne > en) for ne, en, tr in zip(rec["natural_ends"], e, rec["truncated"])):
        raise bad("自然终点 / 截断标记和 controls 的段终点不一致")
    # V14-integ-dyn（Codex V14-integ-dyn P2-2）：判过的段数按 controls 重数一遍，截断段里不过线的不能多于截断段。
    # 判哪些段：非零段；D 类周期驱动在规律审计系统里整段算一个完整窗口（v14_dataset.actions_of），主场景不判（learnability.segments_of）
    if rec.get("class") == "D":
        n_full, n_cut = (1, 0) if _law_v14(spec, variants) else (0, 0)
    else:
        judged = [(s[i], e[i]) for i in range(n) if e[i] > s[i] and any(controls["values"][i])]
        n_full = sum(b+rule["after"] <= sched_mod.HORIZON for _, b in judged)
        n_cut = len(judged)-n_full
    if (acc["n_full"], acc["n_cut"]) != (n_full, n_cut) or acc["cut_fail"] > acc["n_cut"]:
        raise bad(f"段数 n_full {acc['n_full']} / n_cut {acc['n_cut']} / cut_fail {acc['cut_fail']} 和 controls 重数的 "
                  f"{n_full} / {n_cut} 不一致，或 cut_fail > n_cut")
    if _main_v14(spec):
        _main_v14_prand_check(tid, spec, rec, a, bad)
    return acc


def _main_v14_prand_check(tid: int, spec, rec: dict, a: int, bad=None) -> None:
    """V14-integ-dyn（Codex V14-integ-dyn P2-3，fix2 补：分层只能是第 0 次的）：schedule=v14 主场景的系数和 prand 分层按记录的 attempt
    重抽一遍（只重放流 16，不重跑仿真），必须逐位相同。分层不信记录：combo / extrap 先重放第 0 次拿到原始分层，记录里的分层必须是它
    （整数、值相同），再用它重放第 attempt 次（与 v14_scenes.accept 相同）。"""
    from po_jepa import v14_scenes
    bad = bad or (lambda why: ValueError(f"trajectory {tid}: 生成后验收 / v1.4 排程记录不合格（{why}）"))
    pr, coef, mode = rec.get("prand"), rec.get("coefficients"), spec.knobs.prand
    if not isinstance(pr, dict) or pr.get("mode") != mode or not isinstance(coef, dict):
        raise bad(f"prand 记录缺失或 mode 不是数据串的 {mode}")
    stratum = None
    if a and mode != "train":
        stratum = v14_scenes.coefficients(spec.system, tid, mode, 0)[1]["stratum"]
        if type(pr.get("stratum")) is not int or pr["stratum"] != stratum:
            raise bad(f"重抽过的轨迹的分层 {pr.get('stratum')!r} 不是第 0 次抽到的 {stratum}")
    want, meta = v14_scenes.coefficients(spec.system, tid, mode, a, stratum)
    meta = {k: (list(v) if isinstance(v, tuple) else v) for k, v in meta.items()}
    if coef != {k: float(v) for k, v in want.items()} or pr != {"mode": mode, **meta}:
        raise bad("系数或 prand 分层和按记录的 attempt 重抽的结果不同")


# V14-integ-dyn：主场景（双井、单摆、弹球）schedule=v14 的生成器另加这些文件（v1.4 排程行和最小幅值、验收判据、接线）
MAIN_V14_SOURCES = ("src/po_jepa/physlaw/schedule.py", "src/po_jepa/physlaw/learnability.py", "src/po_jepa/v14_scenes.py")


def _main_v14(spec) -> bool:
    """V14-integ-dyn：这个数据集是不是主场景的 v1.4 数据集串（schedule=v14）。"""
    return getattr(spec.knobs, "schedule", None) == "v14"


def _v14_sources(spec, variants) -> tuple:
    return LAW_V14_SOURCES if _law_v14(spec, variants) else MAIN_V14_SOURCES if _main_v14(spec) else ()


def _v14_rule(spec, variants) -> dict:
    """生成后验收判据的当前代码版本（manifest 里每条的 acceptance.rule 必须等于它）。"""
    if _law_v14(spec, variants):
        from po_jepa.physlaw import v14_dataset
        return v14_dataset.rule_record()
    from po_jepa import v14_scenes
    return v14_scenes.rule_record(spec.system)


SCHEDULE_SOURCE = "src/po_jepa/physlaw/schedule.py"   # DSET3-fix1：schedule=v13 的动作生成器版本 = 这个文件的 SHA
TABLETOP_CLOCK_NOTE = ("time_seconds fields are the model clock shared by all v7 systems (tick x 0.25 s, checked by the locked "
                       "runtime/cache.py); physical time = tick x physical_tick_seconds")

def _splits(text):
    names = tuple(s for s in ("train", "validation", "test") if s in text.split(","))
    if not names or set(text.split(",")) - set(names):
        raise SystemExit("--splits 只能是 train/validation/test 的逗号组合")
    return names


def finalize(out, spec, cache, splits=("train", "validation", "test"), variants=None):
    if variants is None:
        from po_jepa import variants
    from po_jepa import encoders, systems
    records, missing, generators, schedulers, regenerated = [], [], set(), set(), []
    law_v14 = _law_v14(spec, variants) or _main_v14(spec)       # V14-integ-dyn：主场景 schedule=v14 同样核
    v14_sources = _v14_sources(spec, variants)
    law_generators, law_accept = set(), []       # V14-integ：v1.4 生成器的版本、每条的生成后验收记录
    for tid in (t for t in spec.trajectory_ids() if spec.split_for(t) in splits):
        folder = out/f"{tid:04d}"
        if not (folder/"COMPLETE.json").exists():
            missing.append(tid); continue
        complete = json.loads((folder/"COMPLETE.json").read_bytes())
        if complete["manifest_sha256"] != cache.file_sha(folder/"manifest.json"):
            raise ValueError(f"trajectory {tid}: manifest SHA mismatch")
        m = json.loads((folder/"manifest.json").read_bytes())
        if (m["system"] != spec.system or m["dataset_count"] != spec.count or m.get("variant", "") != spec.variant
                or m.get("id_space") != spec.id_space):
            raise ValueError(f"trajectory {tid}: encoded for {m['system']}-{m['dataset_count']}")
        # S25b：manifest 的 tubelet 记录要和数据集的调节项一致（tubelet=pair ⇔ 有记录，且记录逐项等于编码定义）
        try:
            variants.check_tubelet_record(m, spec.knobs)
        except ValueError as error:
            raise ValueError(f"trajectory {tid}: tubelet 记录与数据集 {spec.tag} 不一致：{error}") from None
        g = m["generation"]
        if g["evidence_role"] == "real_frozen_encoder" and (
                g.get("encoder_checkpoint_sha256") != encoders.checkpoint_sha256(spec)
                or (g.get("encoder_load_report") or {}).get("sha256") != encoders.checkpoint_sha256(spec)):
            # ENC21：真实编码的轨迹必须是这个数据集 encoder 调节项登记的编码器编的（2.1 和 V-JEPA 2 不能混在一个数据集里）
            raise ValueError(f"trajectory {tid}: encoded with weights {str(g.get('encoder_checkpoint_sha256'))[:12]}, "
                             f"not the {spec.knobs.encoder} checkpoint of {spec.tag}")
        if spec.knobs.changes_timing():
            # S25b3-fix1（Codex 审核 F1）：时间采样的缓存逐帧核实际时刻（= timing.frame_times）和帧数（= 特征的第一维），
            # 这样 tubelet 记录里“前一帧 = 这一帧 − 1 tick”的相对检查落在真实时间轴上
            from po_jepa import timing
            expected = [float(t) for t in timing.frame_times(tid)]
            if (type(m.get("frames")) is not list or type(m.get("shape")) is not list or not m["shape"]
                    or m["shape"][0] != len(expected) or len(m["frames"]) != len(expected)
                    or [f.get("time_ticks") if isinstance(f, dict) else None for f in m["frames"]] != expected):
                raise ValueError(f"trajectory {tid}: 帧数或帧时刻与数据集 {spec.tag} 的 timing.frame_times 不一致")
        if spec.base is not None and (tid < spec.base.count) != ("reused_from" in m):
            # DATA8K：前 base_count 条必须是 reuse 来的（和 2000 条的模型同一份特征），新编号必须是新编码的
            raise ValueError(f"trajectory {tid}: " + ("not reused from " + spec.base.tag if tid < spec.base.count
                                                       else "has reused_from but is a new training trajectory"))
        if spec.system == variants.TABLETOP:
            # TT3-fix1（Codex TT3 #2）：同一数据集的轨迹必须是同一版 tabletop.py 生成的
            generators.add(m["generation"]["generator_source_sha256"].get(TABLETOP_SOURCE))
            if (m.get("physical_tick_seconds") != systems.control_period(spec.system)
                    or m.get("clock_note") != TABLETOP_CLOCK_NOTE):
                raise ValueError(f"trajectory {tid}: 没有记 tabletop 的物理 tick 时长（physical_tick_seconds = "
                                 f"{systems.control_period(spec.system)}），或记的不对")
            # TT6：生成后验收的记录必须和当前 tabletop.py 的验收表一致（第几次抽样、各随机流的种子、判据）
            if m.get("tabletop_acceptance") != _tabletop_acceptance_record(tid, spec.knobs.family or "train"):
                raise ValueError(f"trajectory {tid}: 生成后验收记录（tabletop_acceptance）缺失或与当前 tabletop.py 的验收表不一致")
            if m["tabletop_acceptance"]["attempt"]:
                regenerated.append(tid)
        if law_v14:
            # V14-integ：同一数据集的轨迹必须是同一版 v1.4 生成器生成的；每条都要有生成后验收记录，判据与当前代码一致
            src = m["generation"]["generator_source_sha256"]
            # V14-integ-fix1（Codex P2-3）：比全部生成源码，不只 physlaw 那几个文件
            law_generators.add(json.dumps(src, sort_keys=True))
            acc = _v14_check(tid, m.get("controls") or {}, spec, variants)
            law_accept.append((tid, acc))
        if getattr(spec.knobs, "schedule", None) == "v13":
            # DSET3-fix1（Codex DSET3 P2-1）：同一数据集的轨迹必须是同一版 physlaw/schedule.py 生成的
            choices = m["generation"].get("v13_choices")
            schedulers.add((m["generation"]["generator_source_sha256"].get(SCHEDULE_SOURCE),
                            None if choices is None else json.dumps(choices, sort_keys=True)))
        records.append(dict(trajectory_id=tid, split=m["split"], manifest_sha256=complete["manifest_sha256"],
                            evidence_role=m["generation"]["evidence_role"],
                            max_abs=m["feature_stats"]["max_abs"],
                            relative_rounding_error=m["feature_stats"]["relative_rounding_error"],
                            **({"encode_batch": m["generation"]["encode_batch"]} if "encode_batch" in m["generation"] else {})))
    if missing:
        raise SystemExit(f"还有 {len(missing)} 条没编码完（例如 {missing[:5]}），先把所有分片跑完"
                         + ("（前 2000 条用 reuse，其余用 encode）" if spec.base is not None else ""))
    if len(schedulers) > 1 or any(None in pair for pair in schedulers):
        raise ValueError(f"{spec.tag} 的轨迹来自 {len(schedulers)} 组不同的（physlaw/schedule.py 版本, S8 决定选项）（或没有记），"
                         "新旧动作日程或参数区间不能混在一个数据集里")
    if len(generators) > 1:
        raise ValueError(f"{spec.tag} 的轨迹来自 {len(generators)} 版不同的 tabletop.py（SHA "
                         f"{sorted(str(g)[:12] for g in generators)}），新旧物理不能混在一个数据集里")
    if generators and generators != {cache.file_sha(ROOT/TABLETOP_SOURCE)}:
        # TT4-fix1（Codex TT4 P1）：整套都是旧版（或都没记 SHA）的 tabletop 特征也不能汇总；生成器版本必须是当前的 tabletop.py
        raise ValueError(f"{spec.tag} 的轨迹不是当前 tabletop.py 生成的（记的 SHA {str(next(iter(generators)))[:12]}，"
                         f"现在 {cache.file_sha(ROOT/TABLETOP_SOURCE)[:12]}）；按当前生成器重新编码")
    law_record = {}
    if law_v14:
        if len(law_generators) != 1:
            raise ValueError(f"{spec.tag} 的轨迹来自 {len(law_generators)} 组不同的生成源码，新旧数据不能混在一个数据集里")
        recorded = json.loads(next(iter(law_generators)))
        need = set(_generator_source_names(spec, variants))   # Codex V14-integ-dyn P2-1：配置相关的源码也必须记了
        stale = sorted(f for f in recorded if recorded[f] != cache.file_sha(ROOT/f)) + sorted(need-set(recorded))
        if stale:
            raise ValueError(f"{spec.tag} 的轨迹不是当前代码生成的（{stale} 的 SHA 不同或没记）；按当前生成器重新编码")
        current = tuple(recorded[f] for f in v14_sources)
        gen = sum(1+len(a["rejected"]) for _, a in law_accept)
        rej = sum(len(a["rejected"]) for _, a in law_accept)
        rule = _v14_rule(spec, variants)
        # 生成后验收的汇总（每条 manifest 里的记录加总）；分格的选择偏差报告见 tools/v14_dataset_acceptance.py
        law_record = {("law_v14" if _law_v14(spec, variants) else "main_v14"): dict(
                                      generator_sha256=dict(zip(v14_sources, current)), acceptance_rule=rule,
                                      generated=gen, rejected=rej, reject_share=rej/gen if gen else 0.,
                                      alarm=bool(gen and rej/gen > rule["max_reject"]),
                                      regenerated_ids=sorted(t for t, a in law_accept if a["attempt"]),
                                      cut_fail_counted=sum(a["cut_fail"] for _, a in law_accept))}
    reused = {}
    if spec.base is not None:
        # DATA8K：前 base_count 条都来自同一份源（同一个 report）
        origins = {json.loads((out/f"{t:04d}"/"manifest.json").read_bytes())["reused_from"]["report_sha256"]
                   for t in range(spec.base.count)}
        if len(origins) != 1:
            raise ValueError(f"前 {spec.base.count} 条来自 {len(origins)} 份不同的 {spec.base.tag} 特征")
        reused = dict(reused_from=dict(dataset=spec.base.tag, trajectories=spec.base.count, report_sha256=origins.pop()))
    roles = {r["evidence_role"] for r in records}
    # S25-fix3：每条的编码 batch（不同分片可以用不同 --batch，所以记所有出现过的值）；S25-fix3 以前编的 manifest 没有这一项，
    # 记为 encode_batch_unrecorded 条。全都没记时报告和以前逐字节相同（已有缓存重跑 finalize，encode_report_sha256 不变）。
    batches = [r.get("encode_batch") for r in records]
    batch_record = (dict(encode_batches=sorted({b for b in batches if b is not None}),
                         encode_batch_unrecorded=sum(b is None for b in batches)) if any(b is not None for b in batches) else {})
    report = dict(mode="encode_v7", status="passed", system=spec.system, dataset_count=spec.count,
                  **({"variant": spec.variant} if spec.variant else {}),
                  **({"id_space": spec.id_space} if spec.id_space is not None else {}),
                  splits=dict(train=spec.train, validation=spec.validation, test=spec.test),
                  # P2: encoded with --train-count / --eval-count (absent otherwise)
                  **({"train_count": spec.train} if spec.train_override is not None else {}),
                  **({"eval_count": spec.eval_count} if spec.eval_count is not None else {}),
                  **({"splits_encoded": list(splits)} if tuple(splits) != ("train", "validation", "test") else {}),
                  evidence_roles=sorted(roles), **batch_record,
                  **({"tabletop_generator_sha256": next(iter(generators)),
                      "physical_tick_seconds": systems.control_period(spec.system),
                      # TT6：被生成后验收换过抽样的轨迹（编号）；判据和剔除率见 tools/tabletop_accept.py 的汇总
                      "tabletop_regenerated_ids": sorted(regenerated)} if generators else {}), **reused, **({"tubelet": "pair"} if spec.knobs.tubelet == "pair" else {}),
                  **({"encoder": spec.knobs.encoder} if spec.knobs.encoder != encoders.DEFAULT else {}),
                  **law_record,
                  records=records,
                  max_abs=max(r["max_abs"] for r in records),
                  max_relative_rounding_error=max(r["relative_rounding_error"] for r in records))
    for name in ("report.json", "COMPLETE.json"):
        if (out/name).exists(): (out/name).unlink()
    cache._write_json(out/"report.json", report)
    cache._write_json(out/"COMPLETE.json", dict(report_sha256=cache.file_sha(out/"report.json")))
    print(f"{spec.tag}：{len(records)} 条全部完成；特征最大绝对值 {report['max_abs']:.3g}，"
          f"float16 最大相对舍入误差 {report['max_relative_rounding_error']:.2e}；"
          + (f"编码 batch {report['encode_batches']}" + (f"（另 {report['encode_batch_unrecorded']} 条没记）" if report["encode_batch_unrecorded"] else "")
             if batch_record else "编码 batch 没记（S25-fix3 以前编的缓存）"))


if __name__ == "__main__":
    main()

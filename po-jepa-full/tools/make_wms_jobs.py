"""P9 jepa-wms 三个环境（Push-T、Wall、PointMaze）的任务表（WMS-b，2026-12-16）。

输出 v7 那种纯文本：按 “# =====” 分段，段与段之间有依赖，同一段里的命令互不依赖、可以同时跑；
GPU 命令都写 --device cuda:0（排队系统用 CUDA_VISIBLE_DEVICES 分卡）。训练命令退出码 75 表示已存档、
要原样重排（时间到或收到 SIGTERM/SIGUSR1），0 是完成，2 是登记对不上（换了协议或数据，不能续跑）。

  # 数据：prepare → 三个划分按分片编码 → manifest（真数据在 D 盘，权重和上游 checkout 由 GPU 清单给）
  python tools/make_wms_jobs.py --stage encode --data-root D:/wms/data --out-root D:/wms/out \\
      --upstream-root <vjepa2 checkout> --checkpoint <2.1 权重> --shards 8 > jobs-wms-encode.txt
  # 训练：每个（环境、档位、步数）标定一次 → 三臂 × 三个种子
  python tools/make_wms_jobs.py --stage train --out-root D:/wms/out --run-root D:/wms/runs \\
      --scale 3m --updates 10000 > jobs-wms-train.txt

- 档位和步数必填、不设默认：仿真正式规模由规模阶梯定档，这里跟着定，不悄悄用别的。
- --arms 默认三臂全排（lf = 我们的 A1，tf = A3 匹配 transformer，jepa_wm = A6）；--envs 默认三个环境；
  --seeds 默认 1703–1705。标定只排一次（种子 1703，三臂共用），训练段依赖它。
- --action-mechanism 只收 off（给以后的 M1 动作机制留的开关；在 arms.ACTION_MECHANISMS 里加了新值才能排）。
- 命令用 `python -m po_jepa.wms.*`，在仓库根目录跑，要先 `pip install -e .` 或设 PYTHONPATH=src。
- 同样的参数两次输出逐字节相同。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa.wms import arms  # noqa: E402
from po_jepa.wms import encode as we  # noqa: E402
from po_jepa.wms import envs as ev  # noqa: E402
from po_jepa.wms import training as wt  # noqa: E402

ENVS = ("pusht", "wall", "pointmaze")
STAGES = ("encode", "train")
DEVICE = "cuda:0"


def _cmd(module: str, command: str, **options) -> str:
    parts = ["python", "-m", module, command]
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        parts.append(flag) if value is True else parts.extend([flag, str(value)])
    return " ".join(shlex.quote(p) for p in parts)


def _section(title: str, commands: list[str]) -> list[str]:
    return [f"# ===== {title}（{len(commands)} 条）", *commands]


def encode_jobs(envs, *, data_root, out_root, upstream_root, checkpoint, encoder, shards) -> list[str]:
    module = "po_jepa.wms.encode"
    prepare = [_cmd(module, "prepare", env=e, data_root=data_root, out_root=out_root) for e in envs]
    encode = [_cmd(module, "encode", env=e, data_root=data_root, out_root=out_root, split=s, encoder=encoder,
                   upstream_root=upstream_root, checkpoint=checkpoint, device=DEVICE, shard=f"{k}/{shards}")
              for e in envs for s in we.SPLITS for k in range(shards)]
    manifest = [_cmd(module, "manifest", env=e, out_root=out_root, split=s, encoder=encoder, shards=shards)
                for e in envs for s in we.SPLITS]
    return [*_section("prepare（CPU）", prepare), *_section("encode（GPU）", encode), *_section("manifest（CPU）", manifest)]


def train_jobs(envs, *, out_root, run_root, encoder, scale, updates, arm_list, seeds, action_mechanism,
               time_limit_minutes=None) -> list[str]:
    module = "po_jepa.wms.training"
    common = dict(out_root=out_root, run_root=run_root, encoder=encoder, scale=scale, updates=updates)
    calibrate = [_cmd(module, "calibrate", env=e, **common, device=DEVICE) for e in envs]
    train = [_cmd(module, "train", env=e, **common, arm=a, seed=s, action_mechanism=action_mechanism, device=DEVICE,
                  time_limit_minutes=time_limit_minutes)
             for e in envs for a in arm_list for s in seeds]
    return [*_section(f"calibrate（{scale}，{updates} 步，种子 {wt.CALIBRATION_SEED}）", calibrate),
            *_section("train（退出码 75 原样重排）", train)]


def _csv(value: str, allowed, name: str, cast=str) -> tuple:
    items = tuple(cast(v) for v in value.split(",") if v)
    bad = [v for v in items if v not in allowed]
    if bad or not items:
        raise SystemExit(f"--{name} 只收 {','.join(map(str, allowed))}，收到 {value!r}")
    if len(set(items)) != len(items):
        raise SystemExit(f"--{name} 有重复：{value!r}")
    return items


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--envs", default=",".join(ENVS))
    p.add_argument("--out-root", required=True)
    p.add_argument("--data-root")
    p.add_argument("--upstream-root")
    p.add_argument("--checkpoint")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--run-root")
    p.add_argument("--encoder", default="vjepa21", choices=we.ENCODERS)
    p.add_argument("--scale", choices=arms.SCALES)
    p.add_argument("--updates", type=int, choices=arms.UPDATES)
    p.add_argument("--arms", default=",".join(arms.ARMS))
    p.add_argument("--seeds", default=",".join(map(str, arms.SEEDS)))
    p.add_argument("--action-mechanism", default="off", choices=arms.ACTION_MECHANISMS)
    p.add_argument("--time-limit-minutes", type=float)
    a = p.parse_args(argv)
    envs = _csv(a.envs, ENVS, "envs")
    if set(ENVS) != set(ev.ENVS):
        raise SystemExit("环境登记表和任务表不一致")
    if a.stage == "encode":
        missing = [n for n in ("data_root", "upstream_root", "checkpoint") if getattr(a, n) is None]
        if missing:
            p.error("encode 要 " + "、".join("--" + m.replace("_", "-") for m in missing))
        if a.shards < 1:
            p.error("--shards 至少 1")
        lines = encode_jobs(envs, data_root=a.data_root, out_root=a.out_root, upstream_root=a.upstream_root,
                            checkpoint=a.checkpoint, encoder=a.encoder, shards=a.shards)
    else:
        missing = [n for n in ("run_root", "scale", "updates") if getattr(a, n) is None]
        if missing:
            p.error("train 要 " + "、".join("--" + m.replace("_", "-") for m in missing))
        lines = train_jobs(envs, out_root=a.out_root, run_root=a.run_root, encoder=a.encoder, scale=a.scale,
                           updates=a.updates, arm_list=_csv(a.arms, arms.ARMS, "arms"),
                           seeds=_csv(a.seeds, arms.SEEDS, "seeds", int), action_mechanism=a.action_mechanism,
                           time_limit_minutes=a.time_limit_minutes)
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

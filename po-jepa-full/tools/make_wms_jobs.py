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
  # 规划（WMS-c，2026-12-20 接入）：参照行 random/zero/blind → 三臂 × 种子 × 代价 → A1 动作置零干预 → 汇总
  python tools/make_wms_jobs.py --stage plan --out-root D:/wms/out --data-root D:/wms/data --run-root D:/wms/runs \
      --scale 3m --updates 10000 --jepa-wms-root <jepa-wms@13cf1d9> --upstream-root <vjepa2 checkout> \
      --checkpoint <2.1 权重> --plan-root D:/wms/plan > jobs-wms-plan.txt

- 档位和步数必填、不设默认：仿真正式规模由规模阶梯定档，这里跟着定，不悄悄用别的。
- --arms 默认三臂全排（lf = 我们的 A1，tf = A3 匹配 transformer，jepa_wm = A6）；--envs 默认三个环境；
  --seeds 默认 1703–1705。标定只排一次（种子 1703，三臂共用），训练段依赖它。
- --action-mechanism 只收 off（给以后的 M1 动作机制留的开关；在 arms.ACTION_MECHANISMS 里加了新值才能排）。
- 命令用 `python -m po_jepa.wms.*`，在仓库根目录跑，要先 `pip install -e .` 或设 PYTHONPATH=src。
- plan 段（WMS-c，docs/segments/WMS-c.md §2）：每个环境先排三条参照行（不读模型），再排训练臂 × 种子 × --costs
  （默认 ln_l2 主代价、ln_l1 次代价），再排 --actzero-arms（默认只有 lf，即 A1）在主代价下的动作置零干预；
  最后每个代价一条 planning_report 汇总，写 <plan-root>/<编码器>/<档位标签>/report.<代价>.json。
  训练臂的 --run-dir 就是 train 段写的 <run-root>/<env>/<编码器>/<档位标签>/train/<臂>/seed<k>；规划编码器必须和训练时相同
  （planning 会核），所以 --encoder、--upstream-root、--checkpoint 和 encode 段给的要一样。
  汇总只收完整的 96 个回合和预登记的上游 CEM 配置；所以这里不排缩小的回合数，冒烟也跑完整的 96 回合。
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
STAGES = ("encode", "train", "plan")
DEVICE = "cuda:0"


def _cmd(module: str, command: str, **options) -> str:
    parts = ["python", "-m", module, *([command] if command else [])]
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


def plan_jobs(envs, *, out_root, data_root, run_root, plan_root, jepa_wms_root, upstream_root, checkpoint, encoder,
              scale, updates, arm_list, seeds, costs, actzero_arms) -> list[str]:
    """WMS-c 规划和汇总。结果根是 <plan_root>/<编码器>/<档位标签>，不同档位、步数、编码器不混在一个汇总里。"""
    from po_jepa.wms import planning as pl
    module = "po_jepa.wms.planning"
    root = f"{plan_root.rstrip('/')}/{encoder}/{arms.variant_tag(scale, updates)}"
    common = dict(out=root, jepa_wms_root=jepa_wms_root)

    def pusht(e):     # Push-T 的规划目标读 WMS-a prepare 的 val.npz 和形状表
        return dict(prepared_root=out_root, data_root=data_root) if ev.get(e).goal_source == "dset" else {}

    refs = [_cmd(module, "", env=e, row=r, **common, **pusht(e)) for e in envs for r in pl.REFERENCE_ROWS]
    enc = dict(encoder=encoder, encoder_upstream_root=upstream_root, encoder_checkpoint=checkpoint, device=DEVICE)

    def run_dir(e, a, s):
        return str(wt.job_dir(Path(run_root), wt.Job(env=e, encoder=encoder, scale=scale, updates=updates, seed=s, arm=a)).as_posix())

    trained = [_cmd(module, "", env=e, row=a, **common, **pusht(e), run_dir=run_dir(e, a, s), seed=s, cost=c, **enc)
               for e in envs for a in arm_list for s in seeds for c in costs]
    actzero = [_cmd(module, "", env=e, row=a, **common, **pusht(e), run_dir=run_dir(e, a, s), seed=s, cost=pl.COSTS[0],
                    actions="zero", **enc)
               for e in envs for a in actzero_arms for s in seeds]
    report = [_cmd("po_jepa.wms.planning_report", "", root=root, cost=c, out=f"{root}/report.{c}.json") for c in costs]
    return [*_section("plan 参照行 random/zero/blind（不读模型）", refs), *_section("plan 训练臂（GPU）", trained),
            *_section(f"plan 动作置零干预（{pl.COSTS[0]}）", actzero), *_section("report（CPU，依赖上面三段全部完成）", report)]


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
    p.add_argument("--plan-root", help="plan：规划结果根目录")
    p.add_argument("--jepa-wms-root", help="plan：facebookresearch/jepa-wms checkout @ 13cf1d9")
    p.add_argument("--costs", default="ln_l2,ln_l1", help="plan：规划代价，第一个之外的是次口径")
    p.add_argument("--actzero-arms", default="lf", help="plan：做动作置零干预的臂（默认 A1）；给空串就不排")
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
    elif a.stage == "plan":
        from po_jepa.wms import planning as pl
        missing = [n for n in ("run_root", "scale", "updates", "plan_root", "jepa_wms_root", "upstream_root", "checkpoint")
                   if getattr(a, n) is None]
        if "pusht" in envs and a.data_root is None:
            missing.append("data_root")
        if missing:
            p.error("plan 要 " + "、".join("--" + m.replace("_", "-") for m in missing))
        arm_list = _csv(a.arms, arms.ARMS, "arms")
        if set(arms.ARMS) != set(pl.ARMS):
            raise SystemExit("训练臂登记和规划臂登记不一致")
        actzero = _csv(a.actzero_arms, arm_list, "actzero-arms") if a.actzero_arms else ()
        lines = plan_jobs(envs, out_root=a.out_root, data_root=a.data_root, run_root=a.run_root, plan_root=a.plan_root,
                          jepa_wms_root=a.jepa_wms_root, upstream_root=a.upstream_root, checkpoint=a.checkpoint,
                          encoder=a.encoder, scale=a.scale, updates=a.updates, arm_list=arm_list,
                          seeds=_csv(a.seeds, arms.SEEDS, "seeds", int), costs=_csv(a.costs, pl.COSTS, "costs"),
                          actzero_arms=actzero)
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

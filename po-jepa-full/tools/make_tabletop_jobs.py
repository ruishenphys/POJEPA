"""TT2：生成 MuJoCo 桌面沙盒（tabletop）的编码命令（每行一个独立任务，格式同 make_v8_jobs.py：按 “# =====” 分段，段与段之间有
依赖，同段命令可以同时跑在不同的卡上；GPU 命令都写 --device cuda:0，排队系统用 CUDA_VISIBLE_DEVICES 分卡）。

  python tools/make_tabletop_jobs.py --encoder vjepa2 > jobs-tabletop.txt
  python tools/run_jobs.py jobs-tabletop.txt --gpus 0,1,2,3

画面不预先生成、不拷贝：编码时 tools/encode_v7.py 按轨迹号和随机流在本机现生成（MuJoCo 仿真 + 渲染，约 1 秒/条），再送冻结编码器。
数据集（DATASETS）：
- 主数据 tabletop~pairs=1,tubelet=pair，2000 条，三个划分都编（训练 0…1599 加成对样本分支 1000000…1001599、验证 1600…1799、
  ID 测试 1800…1999，都是 train 族；TT8）；
- 四个留出族 tabletop~family=<族>,tubelet=pair，只编测试段 1800…1999（和主数据测试段同号配对；各族只换一个因素；TT4 起 ood_mass 的重物同时换质量和 μ）。
两帧编码（tubelet=pair）：桌面沙盒是二阶的，一帧看不到速度（docs/segments/TT2.md §3）。

编码器可切换（--encoder，ENCODERS）：特征目录按编码器分开（<--features>/<编码器>/<场景>-<条数>），换编码器不会和旧特征混在一起。
接进正式编码的有 vjepa2（冻结 V-JEPA 2 ViT-g，默认）和 vjepa21（冻结 V-JEPA 2.1 ViT-g，ENC21，docs/segments/ENC21.md）。
ENC21：编码器是数据集调节项 encoder（po_jepa.variants；vjepa2 是默认值，不写进串），所以 vjepa21 的每个数据集调节项多一项
encoder=vjepa21（例如 tabletop~encoder=vjepa21,tubelet=pair），encode_v7 按它选编码器，缓存读取按它核权重 SHA；
--checkpoint 不给时按编码器取默认文件名。dinov2 没接，选它直接报错，不悄悄用 V-JEPA 2 编。

另有一段 CPU 真值导出（--truth，可选）：tools/tabletop_generate.py --no-frames 写每条轨迹的完整真值（接触冲量、推杆做功、环境参数、
MuJoCo 积分状态），给物理考卷和读数核对用，和编码器无关。
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa import datasets, variants  # noqa: E402

COUNT = 2000
# TT8（Jerry 2026-12-17 19:09–19:10 卡 1 甲、卡 2 100%）：主数据的训练段加 TT7 成对样本分支（每条训练母轨迹一条，编号
# 1,000,000 + 母轨迹号；验证段、测试段不变），所有臂用这一份数据
MAIN = "pairs=1,tubelet=pair"
DATASETS = ((MAIN, ("train", "validation", "test")),
            *((variants.format(variants.TABLETOP, variants.parse(variants.TABLETOP, f"family={f},tubelet=pair")), ("test",))
              for f in variants.TABLETOP_FAMILIES))
# 编码器表：名字 → (是否已接进 encode_v7, 编码参数模板, 说明)。新编码器的代码段合入后在这里加一行
ENCODERS = {
    "vjepa2": (True, "--upstream-root {upstream} --checkpoint {checkpoint}",
               "冻结 V-JEPA 2 ViT-g（vjepa2-vitg-fpc64-256），encode_v7 钉死的权重 SHA"),
    "vjepa21": (True, "--upstream-root {upstream} --checkpoint {checkpoint}",
                "冻结 V-JEPA 2.1 ViT-g（vjepa2_1_vitg_384.pt 的 target_encoder，ENC21；调节项 encoder=vjepa21）"),
    "dinov2": (False, None, "DINOv2：正式编码代码段没写（小检验用的是 unified-plan/encoder-v21/scripts 的研究脚本）"),
}


# 各编码器的默认权重文件名（--checkpoint 不给时）
CHECKPOINTS = {"vjepa2": "../checkpoints/vjepa2-vitg-fpc64-256.pth", "vjepa21": "../checkpoints/vjepa2_1_vitg_384.pt"}


def _with_encoder(knobs, encoder):
    """ENC21：给调节项加上 encoder（默认 vjepa2 不写），返回规范写法。"""
    if encoder == "vjepa2":
        return knobs
    return variants.format(variants.TABLETOP, variants.parse(variants.TABLETOP, f"{knobs},encoder={encoder}"))


def datasets_table(count=COUNT, encoder="vjepa2"):
    """→ [(调节项, 划分元组, DatasetSpec)]，调节项是规范写法（ENC21：非默认编码器多一项 encoder=…）。"""
    return [(_with_encoder(knobs, encoder), splits, datasets.DatasetSpec(variants.TABLETOP, count, _with_encoder(knobs, encoder)))
            for knobs, splits in DATASETS]


def lines(encoder="vjepa2", features="../features-tabletop", shards=4, upstream="../vjepa2",
          checkpoint=None, truth=None, count=COUNT):
    if encoder not in ENCODERS:
        raise SystemExit(f"没有编码器 {encoder!r}；可选 {sorted(ENCODERS)}")
    ready, template, note = ENCODERS[encoder]
    if not ready:
        raise SystemExit(f"编码器 {encoder} 还不能用于正式编码：{note}。现在能用的："
                         + ", ".join(k for k, v in ENCODERS.items() if v[0]))
    if type(shards) is not int or shards < 1:
        raise SystemExit("--shards 必须是正整数")
    enc = template.format(upstream=upstream, checkpoint=CHECKPOINTS[encoder] if checkpoint is None else checkpoint)
    root = f"{features}/{encoder}"
    table = datasets_table(count, encoder)
    out = [f"# TT2 MuJoCo 桌面沙盒编码（编码器 {encoder}：{note}）；{len(table)} 个数据集，特征根 {root}",
           "# 画面在本机按种子现生成（MuJoCo），同一数据集的分片要在同一台机器、同一环境上编（渲染后端不同像素会差末位）"]
    out.append("# ===== A 编码（GPU；每个数据集切 %d 片，同段全部可并行）" % shards)
    for knobs, splits, spec in table:
        split_arg = "" if splits == ("train", "validation", "test") else " --splits " + ",".join(splits)
        for i in range(shards):
            out.append(f"python tools/encode_v7.py encode --system {spec.system} --variant {knobs} --trajectories {count}"
                       f"{split_arg} {enc} --output {root}/{spec.tag} --device cuda:0 --shard {i}/{shards}")
    out.append("# ===== B 汇总（CPU，几秒）")
    for knobs, splits, spec in table:
        split_arg = "" if splits == ("train", "validation", "test") else " --splits " + ",".join(splits)
        out.append(f"python tools/encode_v7.py finalize --system {spec.system} --variant {knobs} --trajectories {count}"
                   f"{split_arg} --output {root}/{spec.tag}")
    if truth is not None:
        out.append("# ===== C 真值导出（CPU，和编码器无关；每条约 0.6 s，--workers 按核数调）")
        for knobs, splits, spec in table:
            family = spec.knobs.family or "train"
            ids = [t for t in spec.trajectory_ids() if spec.split_for(t) in splits]
            # TT8：带 pairs 的主数据还有分支编号（1,000,000 + 母轨迹号），按连续编号区间各写一行
            runs = datasets._runs(ids)
            for r in runs:
                # TT8-fix1（Codex TT8 P1-2）：几段写进同一目录时每段一个汇总文件，不互相覆盖
                name = "" if len(runs) == 1 else f" --summary summary_{r.start}-{r.stop}.json"
                out.append(f"python tools/tabletop_generate.py --family {family} --ids {r.start}:{r.stop} --no-frames --workers 4 "
                           f"--out {truth}/{spec.tag}{name}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", default="vjepa2", help=f"编码器：{', '.join(f'{k}（{v[2]}）' for k, v in ENCODERS.items())}")
    p.add_argument("--features", default="../features-tabletop", help="特征根目录（下面再分编码器）")
    p.add_argument("--shards", type=int, default=4, help="每个数据集切几片（每片一张卡）")
    p.add_argument("--upstream-root", default="../vjepa2")
    p.add_argument("--checkpoint", default=None, help=f"编码器权重；不给时按编码器取 {CHECKPOINTS}")
    p.add_argument("--truth", default=None, help="给出目录时加 C 段：CPU 真值导出到 <目录>/<数据集>")
    a = p.parse_args()
    print("\n".join(lines(a.encoder, a.features, a.shards, a.upstream_root, a.checkpoint, a.truth)))


if __name__ == "__main__":
    main()

"""METHOD 开关一（2026-12-05）：在一个数据集训练段的真实特征上拟合粗尺度损失的固定粗码，写 configs/coarse/<数据集标签>.json。

  python tools/fit_coarse_code.py --system van_der_pol --trajectories 2000 --features-root <特征目录>

拟合用训练段每条轨迹第 0、10、20 帧的冻结特征（coarse_code.COARSE_TICKS），每帧逐 token LayerNorm 后平均到 4×4 个区块，所有区块
共用一组前 8 个主成分（coarse_code.fit_coarse_code）。只在 CPU 上算，不训练、不用物理标签，和步数、种子、变体都无关，所以每个数据集
跑一次；--trajectories 8000 的扩训练集沿用 2000 条那一份（同一个标签），这里不收 8000。粗码文件不进源码身份，但模型把它存成 buffer，
检查点读入时逐值核对，换了粗码的检查点读不进来。已有同名文件时不覆盖（先核内容是否相同，相同就只报告）。
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", required=True)
    parser.add_argument("--variant", default="", help="可调数据集的调节项，和编码、训练时相同")
    parser.add_argument("--trajectories", type=int, required=True, choices=(200, 500, 2000))
    parser.add_argument("--features-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="默认 configs/coarse/<数据集标签>.json（训练读的位置）")
    args = parser.parse_args(argv)
    os.environ.update(PO_JEPA_PROTOCOL="v7",
                      PO_JEPA_DATASET=f"{args.system}{'~'+args.variant if args.variant else ''}:{args.trajectories}")
    from po_jepa import datasets
    from po_jepa.coarse_code import COARSE_TICKS, fit_coarse_code
    from po_jepa.runtime import cache, checks, data
    spec = datasets.active()
    if spec.base is not None:
        parser.error("扩训练集沿用基础数据集的粗码：在 2000 条上跑")
    ids = [spec.train_id(i) for i in range(spec.train)]
    # TT4-fix2（Codex TT4-fix1 P1）：先核整套缓存（沙盒还核生成器版本），再逐窗口核 manifest，和训练读缓存的口径一样
    approved = data.approved_cache_metadata(args.features_root, splits=("train",))

    def frames():
        for tid in ids:
            for tick in COARSE_TICKS:
                window = cache.read_window(args.features_root/f"{tid:04d}", start_tick=tick, duration_cycles=1.,
                                           expected_split="train", device="cpu")
                if window.provenance["actual_manifest_sha256"] != approved["manifest_sha256_by_id"][tid]:
                    raise ValueError(f"轨迹 {tid} 的 manifest 和已核的整套缓存不一致")
                grid = window.inputs.grid
                if (grid.height, grid.width) != (16, 16):
                    raise ValueError("the coarse code is fitted on the canonical 16x16 training grid")
                yield window.inputs.raw_z

    record = fit_coarse_code(frames(), 16, 16)
    record.update(dataset=spec.calibration_tag, trajectories=len(ids), ticks=list(COARSE_TICKS), split="train",
                  grid=[16, 16], features_root=str(args.features_root.resolve()))
    path = args.output or checks.coarse_code_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False)+"\n"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        same = all(old.get(k) == record[k] for k in ("mean", "basis", "scale", "dataset", "trajectories", "ticks"))
        print(f"{path} 已存在，{'内容相同，不改' if same else '内容不同：没有覆盖，请先确认再手动删除旧文件'}")
        return 0 if same else 1
    path.write_text(data, encoding="utf-8")
    ratio = sum(record["explained_variance_ratio"])
    print(f"粗码已写 {path}：{record['samples']} 个区块样本，前 {record['dims']} 个主成分解释区块特征方差 {ratio:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

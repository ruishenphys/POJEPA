"""MS（2026-12-13）：正式任务表 tools/make_v8_jobs.py 改成主结构后 --scale 必填，档位下只能排 TIER_CONDITIONS、
TIER_ADDON_CONDITIONS（其余条件在档位下还没有配法，报错）。各测试文件里调任务表的小函数经 formal_args 补上这两个参数，
期望值照写死（不读被测文件的常量）。"""

SCALE = "1m"
MAIN = ("po_jepa_full", "po_jepa_no_consistency", "matched_transformer", "identity")
ADDON = ("po_jepa_time_only", "po_jepa_space_only", "po_jepa_rollout_sup")
ROOT_FULL = f"../results-v8/full-s{SCALE}"
ROOT_PILOT = f"../results-v8/pilot-s{SCALE}"
FLAGS = ("--temporal-partition dyadic --readout-init xavier --modes 16 --complement shared --time-weight-scale 1 "
         "--space-weight-scale 1 --spectral-cap none --damping-floor 0 --readout-inverse b --segment-truth 0 "
         f"--bounded-expansion be --scale {SCALE}")


def formal_args(args, scale=SCALE):
    """没写 --scale 时补 --scale 1m；没写 --conditions 时按阶段补档位下能排的条件（补跑阶段 ADDON，其余 MAIN）。"""
    args = list(args)
    if "--scale" not in args:
        args += ["--scale", scale]
    if "--conditions" not in args and "--stage" in args:
        stage = args[args.index("--stage")+1]
        args += ["--conditions", ",".join(ADDON if stage.startswith("addon") else MAIN)]
    return args

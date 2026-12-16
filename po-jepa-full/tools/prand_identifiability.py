"""PRAND：逐轨迹参数的范围扫描（只用仿真器，不经画面和编码器）。docs/segments/PRAND.md §2 的表由它生成。

对 variants.PRAND 里每个场景的每个参数 p，用同一条轨迹（同一编号：初值、下达动作相同）、其余参数取这条轨迹的 train 抽样，
只把 p 换成两个值 A、B：取 A 下整条轨迹在 t0 − K 的真实状态，用 B 推 K 个 tick，和 A 的真实状态比，取 K 帧里全部物体
位置差的均方根（像素；wave 是 128×128 整场 u 的均方根，单位是场幅：画面像素 = 背景 + u·(颜色 − 背景)，所以
0.01 场幅约等于 1–2 个灰度级）。两个方向都算。
做法与排查报告 §2.3 的 ctx_identifiability.py 相同（那里比的是数据集级的变体）。
  - span：A、B = 训练区间两端（lo、hi）；
  - step：A、B = 训练区间（按抽样刻度）的 0.5 和 0.7 分位，是“相邻 1/5 区间”能不能分开，代表分辨率；
  - ext：A = 训练区间靠外推一侧的端点，B = 外推区间的远端，代表外推考的是多大的差别。
另外每种模式（train、combo、extrap）各跑 STAB_IDS 条整轨迹，记出界报错数和贴软墙 / 进缓冲的帧比例（稳定性）。

用法：python tools/prand_identifiability.py <输出.json> [--ids 24] [--stab 100] [--scenes pendulum,cart_pole]
      python tools/prand_identifiability.py --table <输出.json>     # 打印 PRAND.md §2 的表
"""
import argparse, itertools, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from po_jepa import configuration, datasets, systems, variants  # noqa: E402

BASE = {"double_well": "", "multi_particle": "", "landscape": "shape=multi_well", "push": "policy=goal", "pendulum": "",
        "cart_pole": "", "bouncing_balls": "", "spring_chain": "", "wave": ""}
T0S = (8, 12, 16, 20, 24)
KS = (4, 8)
FLOOR = 2.3      # V-JEPA 2 单摆位置感知底（像素，PEXAM2 缩减集），排查报告 §2.3 的对照尺度


def spec_for(system, params, extra=None):
    knobs = [BASE[system]] if BASE[system] else []
    knobs += [f"{k}={float(v)!r}" for k, v in sorted(params.items())]
    if extra:
        knobs.append(extra)
    return datasets.parse(f"{system}~{','.join(knobs)}:2000")


def positions(system, h):
    if system in variants.SECOND_ORDER:
        if system == "wave":
            return np.asarray(h)                           # 整场 u（128×128，场幅）
        c = configuration.configuration(system, h, {})*configuration.PX[system]
        if system == "cart_pole":                          # 构形 (x, bob_x, bob_y) 是两个物体：补上小车的 y = 0，按 2 个物体归一（Codex PRAND1 F5）
            c = np.insert(c, 1, 0.)
        return c
    if system == "push":
        return np.asarray(h[:4])*48.
    return np.asarray(h)*48.


def rms_gap(system, ha, hb):
    d = []
    for x, y in zip(ha, hb):
        a, b = positions(system, x), positions(system, y)
        d.append(np.linalg.norm(a-b)/math.sqrt(len(a)/2) if system != "wave" else np.linalg.norm(a-b)/math.sqrt(len(a)))
    return float(math.sqrt(np.mean(np.square(d))))


def pair_gaps(system, pa, pb, ids):
    """→ {K: [每个窗口的差距]}，A → B、B → A 两个方向。
    B 的续算用 A 的下达动作（controls=）：goal / mixed 策略按参数推算动作（push 的 kin = 2·drive），不传的话差距里混进了
    策略效应，不是纯物理差别（Codex PRAND1 F4）。"""
    res = {K: [] for K in KS}
    for (p1, p2) in ((pa, pb), (pb, pa)):
        sa, sb = spec_for(system, p1), spec_for(system, p2)
        for i in ids:
            datasets._set_for_tests(sa)
            S = systems.get()
            ca = systems.commanded_controls(i)
            try:
                full = S.variant_trajectory(i, sa.knobs, controls=ca)
            except ValueError:
                continue
            view = (lambda st: st[:128*128]) if system == "wave" else (lambda st: S.hidden(st[None])[0])   # wave：整场 u（128×128）
            ha_all = [view(full[k]) for k in range(len(full))]
            for K in KS:
                for t0 in T0S:
                    s = t0-K
                    datasets._set_for_tests(sb)
                    try:
                        sim = S.variant_trajectory(i, sb.knobs, controls=ca, start=s, state=full[s], ticks=K)
                    except ValueError:
                        continue
                    hb = [view(sim[k]) for k in range(1, K+1)]
                    res[K].append(rms_gap(system, ha_all[s+1:s+K+1], hb))
    return res


def summary(v):
    v = np.asarray(v)
    if not len(v):
        return None
    return dict(n=int(len(v)), p10=round(float(np.percentile(v, 10)), 3), median=round(float(np.median(v)), 3),
                p90=round(float(np.percentile(v, 90)), 3), below_1px=round(float(np.mean(v < 1.)), 3),
                below_floor=round(float(np.mean(v < FLOOR)), 3))


def scan_param(job):
    system, name, ids = job
    r = variants.PRAND[system][name]
    out = {}
    cases = {"span": (r.value(0.), r.value(1.)), "step": (r.value(.5), r.value(.7))}
    if r.ext_lo is not None:
        near, far = (r.hi, r.ext_hi) if r.ext_lo == r.hi else (r.lo, r.ext_lo)
        cases["ext"] = (near, far)
    for case, (a, b) in cases.items():
        acc = {K: [] for K in KS}
        for i in ids:
            base = variants.prand_draw(system, "train", i)
            g = pair_gaps(system, {**base, name: a}, {**base, name: b}, [i])
            for K in KS:
                acc[K] += g[K]
        out[case] = dict(values=[round(a, 4), round(b, 4)], **{f"K{K}": summary(acc[K]) for K in KS})
    return system, name, out


def stability(job):
    system, mode, ids = job
    spec = datasets.parse(f"{system}~{','.join(x for x in (BASE[system], f'prand={mode}') if x)}:2000")
    datasets._set_for_tests(spec)
    S = systems.get()
    errors, frames, wall, worst = 0, 0, 0, 0.
    for i in ids:
        try:
            st = S.variant_trajectory(i, spec.knobs)
        except ValueError:
            errors += 1
            continue
        h = np.stack([S.hidden(st[k:k+1])[0] for k in range(len(st))])
        frames += len(h)
        if system in ("double_well", "multi_particle", "landscape"):
            lim = S.WALL
            wall += int((np.abs(h) > lim).any(1).sum()); worst = max(worst, float(np.abs(h).max()))
        elif system == "push":
            wall += int((np.abs(h[:, 2:4]) > 1.6).any(1).sum()); worst = max(worst, float(np.abs(h[:, 2:4]).max()))
        elif system == "cart_pole":
            wall += int((np.abs(h[:, 0]) > 1.6).sum()); worst = max(worst, float(np.abs(h[:, 0]).max()))
        elif system == "pendulum":
            worst = max(worst, float(np.abs(np.diff(h[:, 0])).max()/math.pi))
        elif system in ("bouncing_balls", "spring_chain"):
            n = h.shape[1]//4
            worst = max(worst, float(np.abs(h[:, :2*n]).max()))
    return system, mode, dict(trajectories=len(ids), errors=errors, wall_or_buffer_frames=round(wall/max(frames, 1), 4),
                              worst=round(worst, 3))


def table(path):
    """扫描结果 JSON → PRAND.md §2 的 markdown 表（K = 4 / 8 的中位差距，括号里是低于感知底的窗口比例）。"""
    res = json.load(open(path))
    meta = res.pop("_meta")
    print(f"扫描：每个参数 {meta['ids']} 条轨迹 × 起点 {tuple(meta['t0'])} × 两个方向；感知底 {meta['floor_px']} 像素"
          f"（wave 是 128×128 整场 u 的均方根，单位场幅，没有感知底对照）。\n")
    n = {c[K]["n"] for r in res.values() for o in r["params"].values() for c in o.values() for K in ("K4", "K8") if c and c.get(K)}
    print(f"每格的窗口数：{'、'.join(map(str, sorted(n)))}（{meta['ids']} 条 × {len(meta['t0'])} 个起点 × 2 个方向，出界的窗口不计）。"
          "括号里是低于感知底的窗口比例（wave 不适用）。\n")
    print("| 场景 | 参数 | 训练区间 | 外推区间 | 两端（K=4 / K=8） | 相邻 1/5（K=4 / K=8） | 外推（K=4 / K=8） |")
    print("|---|---|---|---|---|---|---|")
    for s, r in res.items():
        # wave 的差距单位是场幅，与像素感知底不可比：不报低于感知底的比例（Codex PRAND1 F6）
        f = lambda c: "—" if c is None else " / ".join(
            f"{c[K]['median']:.2g}" + ("" if s == "wave" else f"（{c[K]['below_floor']:.0%}）") for K in ("K4", "K8"))
        for n, o in r["params"].items():
            lo, hi, elo, ehi, log = meta["prand_table"][s][n]
            ext = "—" if elo is None else f"[{elo:g}, {ehi:g}]"
            print(f"| {s} | `{n}` | [{lo:g}, {hi:g}]{'（对数）' if log else ''} | {ext} | {f(o.get('span'))} | {f(o.get('step'))} | {f(o.get('ext'))} |")
    print("\n| 场景 | train 出界报错 / 贴墙帧 | combo | extrap |\n|---|---|---|---|")
    for s, r in res.items():
        st = r["stability"]
        print(f"| {s} | " + " | ".join(f"{st[m]['errors']}/{st[m]['trajectories']}，{st[m]['wall_or_buffer_frames']:.1%}" for m in variants.PRAND_MODES) + " |")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--table":
        return table(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ids", type=int, default=24)
    ap.add_argument("--stab", type=int, default=100)
    ap.add_argument("--scenes", default=",".join(variants.PRAND))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    scenes = a.scenes.split(",")
    ids = list(range(a.ids))
    jobs = [(s, n, ids) for s in scenes for n in variants.PRAND[s]]
    stab = [(s, m, list(range(a.stab))) for s in scenes for m in variants.PRAND_MODES]
    t = time.time()
    with Pool(a.workers) as pool:
        scan = pool.map(scan_param, jobs, chunksize=1)
        st = pool.map(stability, stab, chunksize=1) if a.stab else []
    res = {s: {"params": {}, "stability": {}} for s in scenes}
    for s, n, o in scan:
        res[s]["params"][n] = o
    for s, m, o in st:
        res[s]["stability"][m] = o
    res["_meta"] = dict(ids=a.ids, t0=T0S, K=KS, floor_px=FLOOR, seconds=round(time.time()-t),
                        prand_table={s: {n: [r.lo, r.hi, r.ext_lo, r.ext_hi, r.log] for n, r in variants.PRAND[s].items()} for s in scenes})
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    for s in scenes:
        print(f"== {s}  稳定性 {res[s]['stability']}")
        for n, o in res[s]["params"].items():
            row = []
            for case in ("span", "step", "ext"):
                if case in o:
                    k4, k8 = o[case]["K4"], o[case]["K8"]
                    if k4 and k8:
                        row.append(f"{case} {o[case]['values']}: K4 中位 {k4['median']}（<底 {k4['below_floor']:.0%}） K8 {k8['median']}（<底 {k8['below_floor']:.0%}）")
            print(f"   {n}: " + " | ".join(row))


if __name__ == "__main__":
    main()

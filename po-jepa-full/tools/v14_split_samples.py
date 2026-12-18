"""V14-split sample renders: for each of the five scenes, three trajectories (two ordinary ones from the dry-run block and one
at the weakest parameter corner), as a trace figure and one animated GIF per scene (rendered frames, 4 frames per second =
real time at 0.25 s / tick, with the action arrow and the tick drawn on a strip below).
Usage: python tools/v14_split_samples.py OUT_DIR"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from po_jepa.physlaw import textbook as TB, textbook_m2 as T  # noqa: E402
from v14_split_weakest_corner import BASE, corner  # noqa: E402

TITLES = {"tilt_single_puck": "运动学 ① 倾斜桌面上一个冰球", "tilt_many_pucks": "运动学 ③ 同一倾斜下几个冰球",
          "push_single_puck": "牛顿 ① 推一个冰球", "push_all_pucks": "牛顿 ② 同一推力推几个冰球",
          "push_one_puck_of_many": "牛顿 ③ 只推其中一个（带圈的）"}


def pick_ids(m, k=2):
    """The first ids of the dry-run block whose classes differ (A or A0 first, then B or E), for variety."""
    out, seen = [], set()
    for i in range(200):
        c = m.plan(BASE+i).cls
        if c not in seen and c in ("A", "A0", "B", "E"):
            out.append(BASE+i); seen.add(c)
        if len(out) == k:
            break
    return out


def label(st, corner_flag):
    p = st.params
    s = f"{'最弱角 ' if corner_flag else ''}γ={p['gamma']:.2f} μ={p['mu']:.2f}"
    if st.params["mode"] != "gravity":
        s += f" m0={p['m0']:.2f}"
    return s


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont
    plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
    font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 13)
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(5, 3, figsize=(12, 20))
    for r, (name, m) in enumerate(T.MODELS.items()):
        cases = [(i, m.setup(i), False) for i in pick_ids(m)]
        cid = BASE+3
        cases.append((cid, m.setup(cid, params=corner(m)), True))
        panels = []
        for c, (tid, st, cf) in enumerate(cases):
            sch = m.plan(tid); u = sch.u
            X = m.trajectory(st, u)[1:]                    # ticks 0..64
            n = m.n_of(st)
            P = X[:, :2*n].reshape(len(X), n, 2)
            ax = axes[r, c]
            ax.imshow(m.draw(X[-1:], st)[0], extent=(0, 256, 0, 256))
            for i in range(n):
                col = st.appearance["colors"][i]/255.
                ax.plot(P[:, i, 0], P[:, i, 1], "-", color=col, lw=1.2)
                ax.plot(P[:, i, 0], P[:, i, 1], ".", color=col, ms=3)
                ax.plot(*P[0, i], "o", mfc="none", mec="k", ms=9)
            pushed = np.flatnonzero(np.any(u != 0, axis=1))
            ax.set_title(f"{TITLES[name] if c == 0 else ''}\n编号 {tid} 类 {sch.cls} · {label(st, cf)}\n"
                         f"推力 tick 数 {len(pushed)}/64", fontsize=8.5)
            ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.set_xticks([]); ax.set_yticks([])
            frames = m.draw(X, st)
            strip = []
            for f in range(len(frames)):
                im = Image.new("RGB", (256, 300), (255, 255, 255))
                im.paste(Image.fromarray(frames[f]), (0, 0))
                d = ImageDraw.Draw(im)
                uf = u[min(f, 63)] if f < 64 else np.zeros(2)
                d.text((4, 258), f"{'最弱角' if cf else '编号 '+str(tid)} 类 {sch.cls}", fill=(0, 0, 0), font=font)
                d.text((4, 278), f"tick {f:2d}  u=({uf[0]:+.2f},{uf[1]:+.2f})", fill=(0, 0, 0), font=font)
                cx, cy = 230, 278
                d.ellipse((cx-18, cy-18+2, cx+18, cy+18+2), outline=(180, 180, 180))
                d.line((cx, cy+2, cx+36*uf[0], cy+2-36*uf[1]), fill=(200, 30, 30), width=3)
                strip.append(im)
            panels.append(strip)
        gif = [Image.new("RGB", (256*3+8, 320), (255, 255, 255)) for _ in panels[0]]
        for f, g in enumerate(gif):
            ImageDraw.Draw(g).text((4, 2), TITLES[name]+"（4 帧/秒 = 实时；右下红箭头 = 动作）", fill=(0, 0, 0), font=font)
            for c, strip in enumerate(panels):
                g.paste(strip[f], (c*(256+4), 20))
        gif[0].save(out/f"{TB.SCENE_OF[name].system}_{TB.SCENE_OF[name].scene_order}_{name}.gif", save_all=True,
                    append_images=gif[1:], duration=250, loop=0)
    c = T.CONFIGS[T.ACTIVE]
    fig.suptitle(f"原 M2 拆出的 5 个场景（参数组 {T.ACTIVE}：g0={c['G0']}, F0={c['F0']}）：每行左两条普通轨迹，右一条最弱参数角"
                 f"（γ={c['gamma_hi']}、μ={c['mu_hi']}、μs/μk=1.5、质量 2）\n"
                 "线 = 64 tick 的轨迹（每点 1 tick），黑圈 = tick 0 的位置，底图 = 最后一帧", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out/"fig1_scene_examples.png", dpi=110)


if __name__ == "__main__":
    main()

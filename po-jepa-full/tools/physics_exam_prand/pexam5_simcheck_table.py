"""PEXAM5: Markdown tables from pexam5_simcheck.py outputs (one JSON per scene x prand mode).

  python -I pexam5_simcheck_table.py <dir with <scene>_<mode>.json> > table.md

Table 1: true law reproduces the data (max abs difference, frames bitwise). Table 2: number of (readout, T) cells where at least
8 of the 16 directions reach each consequence tier. Table 3: per readout and horizon T, how many of the 16 directions reach each
consequence tier r_k (spec §12.2 needs >= 8), per tier of the data (train / combo / extrap). Table 4: per prand_meta stratum (combo:a+b / extrap:a), the median direction D at dose 15 % on Q-main position, T = max.
"""
import json
import sys
from pathlib import Path

MODES = ("train", "combo", "extrap")
d = {}
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    j = json.loads(f.read_text())
    d[j["scene"], j["prand"]] = j
scenes = list(dict.fromkeys(s for s, _ in d))

print("## 1. 真定律从真起点复现数据\n")
print("| 场景 | " + " | ".join(f"{m} 最大差 / 画面逐位" for m in MODES) + " |")
print("|---|" + "---|"*len(MODES))
for s in scenes:
    cells = []
    for m in MODES:
        j = d.get((s, m))
        if j is None:
            cells.append("—"); continue
        law = f"{j['true_law_maxabs']:.1e} {'✓' if j['true_law_pass'] else '✗'}" if "true_law_maxabs" in j else "旧版输出"
        cells.append(f"{law} / {'✓' if j['frames_bitwise'] else '✗'}({j['frames_checked']})")
    print(f"| {s} | " + " | ".join(cells) + " |")

print("\n## 2. 够得着的格子数（读数 × T 里，16 个方向至少 8 个够得着这一档的格子 / 全部格子）\n")
print("| 场景 | 档位 | " + " | ".join(MODES) + " |")
print("|---|---|" + "---|"*len(MODES))
for s in scenes:
    for k, nm in (("light", "轻 5%"), ("medium", "中 15%"), ("heavy", "重 30%")):
        cells = []
        for m in MODES:
            j = d.get((s, m))
            if j is None:
                cells.append("—"); continue
            c = [x["reach"][k] >= 8 for byT in j["readouts"].values() for x in byT.values()]
            cells.append(f"{sum(c)}/{len(c)}")
        print(f"| {s} | {nm} | " + " | ".join(cells) + " |")

print("\n## 3. 16 个方向里够得着各档的方向数（轻/中/重；§12.2 要 ≥ 8）\n")
print("| 场景 | 读数 | T | " + " | ".join(MODES) + " |")
print("|---|---|---|" + "---|"*len(MODES))
for s in scenes:
    ref = next(d[s, m] for m in MODES if (s, m) in d)
    for ro, byT in ref["readouts"].items():
        for T in byT:
            cells = []
            for m in MODES:
                j = d.get((s, m))
                c = None if j is None else j["readouts"].get(ro, {}).get(T)
                cells.append("—" if c is None else "/".join(str(c["reach"][k]) for k in ("light", "medium", "heavy")))
            print(f"| {s} | {ro} | {T} | " + " | ".join(cells) + " |")

print("\n## 4. 分层：Q-main 位置、最长 T、剂量 15% 的方向 D 中位数\n")
print("| 场景 | 档 | 层（窗口数）: D |")
print("|---|---|---|")
for s in scenes:
    for m in ("combo", "extrap"):
        j = d.get((s, m))
        if j is None or "main_pos" not in j["readouts"]:
            continue
        T = max(j["readouts"]["main_pos"], key=int)
        c = j["readouts"]["main_pos"][T]
        st = c.get("strata", {})
        txt = "；".join(f"{k or '（无）'}（{v['windows']}）: {v['D_dir_median'].get('0.15', float('nan')):.3f}" for k, v in st.items())
        print(f"| {s} | {m} | 全部: {c['D_dir_median'].get('0.15', float('nan')):.3f}；{txt} |")

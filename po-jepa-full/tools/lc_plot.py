"""LC1: learning curves of one system with the decision thresholds drawn in (needs matplotlib).

  python tools/lc_plot.py --system kinematics --runs /runs/kinematics --out /return/kinematics-curves.png

One row per scene, one column per metric reported by some scene. Points: seed-2703 curve (o), seed-2704 at 100 % (x), add runs (s),
confirmation run (*). Lines: D_100 + delta (add threshold for the 50 % point, dashed) and D_100 + delta/2 (reduce
limit, dotted). The title states the verdict and the final count. The plot recomputes the decision with the same
library as lc_decide.py, so the two cannot disagree.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from po_jepa import learning_curve as lc  # noqa: E402

DEFAULT_LAYOUT = Path(__file__).resolve().parents[1]/"configs"/"learning_curve"/"lc_prerun_layout.json"


def plot(decision: dict, runs: list, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scenes = list(decision["scenes"])
    base = decision["layout"]["base_train"]
    metrics = [m for m in lc.METRICS if any(m in decision["scenes"][s]["metrics"] for s in scenes)]
    fig, axes = plt.subplots(len(scenes), len(metrics), figsize=(3.4*len(metrics), 2.6*len(scenes)), squeeze=False)
    confirm = next((r for r in runs if r.role == "confirm"), None)
    for i, scene in enumerate(scenes):
        row = decision["scenes"][scene]
        for j, m in enumerate(metrics):
            ax = axes[i][j]
            if m not in row["metrics"]:
                ax.text(.5, .5, "no eligible windows", ha="center", va="center", transform=ax.transAxes, fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            r = row["metrics"][m]
            xs = [f*base for f in lc.FRACTIONS]
            ys = [r["D"][str(f)] for f in lc.FRACTIONS]
            ax.plot(xs, ys, "o-", color="#1f5fa8", label="seed 2703")
            if r["D100_seed2704"] is not None:
                ax.plot([base], [r["D100_seed2704"]], "x", color="#c0392b", ms=8, label="seed 2704")
            for st in row["add_steps"]:
                ax.plot([st["count"]], [st["metrics"][m]["D"]], "s", color="#2e8b57", label="add run")
            if confirm is not None:
                ax.plot([confirm.counts[scene]], [confirm.metrics[scene][m].value], "*", color="#8e44ad", ms=11,
                        label="confirmation")
            ax.axhline(r["D"]["1.0"]+r["delta"], ls="--", color="0.35", lw=1, label="D100 + delta")
            ax.axhline(r["D"]["1.0"]+r["reduce_limit"], ls=":", color="0.35", lw=1, label="D100 + delta/2")
            ax.set_xscale("log", base=2)
            ax.set_xticks([200, 400, 800, 1600, 3200, 6400][:6])
            ax.set_xticklabels(["200", "400", "800", "1600", "3200", "6400"], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_title(f"{m}  delta={r['delta']:.4f}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{scene}\n{row['curve_verdict']} -> {row['final_count']}", fontsize=8)
            if i == len(scenes)-1:
                ax.set_xlabel("training trajectories", fontsize=8)
    uniq = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            uniq.setdefault(lab, h)
    if uniq:
        fig.legend(uniq.values(), uniq.keys(), loc="lower center", bbox_to_anchor=(.5, .955), ncol=len(uniq),
                   fontsize=8, frameon=False)
    fig.suptitle(f"{decision['system']}: learning curves on validation (lower is better)", y=.995, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    layout = lc.load_layout(args.layout)
    runs = lc.load_runs(args.runs, layout)
    plot(lc.decide(runs, args.system, layout), runs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

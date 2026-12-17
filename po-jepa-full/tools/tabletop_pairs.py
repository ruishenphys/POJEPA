"""TT7: paired samples of the tabletop sandbox, "same start, only the actions change" (Jerry 2026-12-17 14:25 UTC;
tabletop.accept_branch, docs/segments/TT7.md).

For every train parent of the coverage (0..7999 = every train id a registered tabletop dataset uses), whether or not the
plan selects it at the current PAIR_SHARE (so the table does not depend on the share), the branch is drawn and passed
through the post-generation acceptance (a draw identical to the parent's actions is redrawn and counted apart). Writes one JSON line per parent and a summary: branch reject share (alarm above
tabletop.ACCEPT_MAX_REJECT), failing segments by length / reason / prefix-or-suffix, fork tick and first-differing-tick
histograms, the number of paired windows per horizon (tabletop.paired_window_starts), and the counts at shares 0.25 /
0.5 / 1. With --write it rewrites the <pair-table> block of src/po_jepa/tabletop.py (PAIR_COVERAGE, BRANCH_RETRIES,
BRANCH_DROPPED; the last is filled only when PAIR_REJECT is "drop").

usage: python tools/tabletop_pairs.py OUT_DIR [--workers 4] [--write] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa import tabletop as tt      # noqa: E402

COVERAGE = (0, 8000)
HORIZONS = (1, 2, 4, 8)
SHARES = (.25, .5, 1.)
BLOCK = re.compile(r"(# <pair-table:begin>\n)(.*?)(# <pair-table:end>\n)", re.S)


def _one(parent: int) -> dict:
    r = tt.accept_branch(parent, mode="actions")
    r["u_select"] = tt.pair_plan(parent)["u_select"]
    r["n_fork_candidates"] = len(tt.fork_candidates(tt.default_segments(parent, tt.dataset_env(parent))))
    r["paired_windows"] = {str(T): len(tt.paired_window_starts(r["fork"], r["first_diff"], T)) for T in HORIZONS}
    return r


def summarize(rows: list[dict]) -> dict:
    identical = sum(rej.get("identical", False) for r in rows for rej in r["rejected"])
    rejected = sum(not rej.get("identical", False) for r in rows for rej in r["rejected"])   # visibility rejections
    generated = len(rows)+rejected                  # draws that went through the visibility check
    by_len, by_reason, by_place = Counter(), Counter(), Counter()
    for r in rows:
        for rej in r["rejected"]:
            for s in rej["failing"]:
                by_len[str(s["length"])] += 1
                by_reason[str(s["reason"])] += 1
                by_place["prefix" if s["prefix"] else "suffix"] += 1
    share = rejected/generated
    out = dict(
        rule=dict(line_px=tt.accept_line_px(), after_ticks=tt.ACCEPT_AFTER, max_reject=tt.ACCEPT_MAX_REJECT,
                  fork_range=[tt.PAIR_FORK_MIN, tt.PAIR_FORK_MAX], reject_mode_in_file=tt.PAIR_REJECT,
                  share_in_file=tt.PAIR_SHARE, branch_tag=tt.BRANCH_TAG, branch_id_base=tt.BRANCH_ID_BASE),
        coverage=list(COVERAGE), parents=len(rows), branches_generated=generated, branches_rejected=rejected,
        reject_share=share, alarm=bool(share > tt.ACCEPT_MAX_REJECT), identical_draws_redrawn=identical,
        parents_with_redrawn_branch=sum(r["branch_attempt"] > 0 for r in rows),
        max_branch_attempt=max(r["branch_attempt"] for r in rows),
        dropped_if_drop_mode=sum(r["branch_attempt"] > 0 for r in rows),
        failing_segments_by_length=dict(by_len), failing_segments_by_reason=dict(by_reason),
        failing_segments_prefix_or_suffix=dict(by_place),
        min_full_peak_px_accepted=min((r["min_full_peak_px"] for r in rows if r["min_full_peak_px"] is not None),
                                      default=None),
        cut_below_line_counted_only=sum(r["n_cut_fail"] for r in rows),
        fork_hist={str(k): v for k, v in sorted(Counter(r["fork"] for r in rows).items())},
        fork_minus_first_diff_hist={str(k): v for k, v in sorted(Counter(
            r["first_diff"]-r["fork"] for r in rows).items())},
        paired_windows_per_parent={str(T): dict(mean=sum(r["paired_windows"][str(T)] for r in rows)/len(rows),
                                                zero=sum(r["paired_windows"][str(T)] == 0 for r in rows))
                                   for T in HORIZONS},
        suffix_frames_mean=sum(tt.TICKS-r["fork"] for r in rows)/len(rows),
        by_share={str(s): dict(paired=sum(r["u_select"] < s for r in rows)) for s in SHARES},
        redrawn_parent_ids=[r["parent_id"] for r in rows if r["branch_attempt"] > 0])
    return out


def table_text(rows: list[dict]) -> str:
    retries = sorted((r["parent_id"], r["branch_attempt"]) for r in rows if r["branch_attempt"] > 0)
    dropped = [p for p, _ in retries] if tt.PAIR_REJECT == "drop" else []
    return (f"PAIR_COVERAGE = ({COVERAGE[0]}, {COVERAGE[1]})\n"
            f"BRANCH_RETRIES = {{{', '.join(f'{p}: {a}' for p, a in retries)}}}\n"
            f"BRANCH_DROPPED = ({''.join(f'{p}, ' for p in dropped).rstrip()})\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="check only the first N parents (no --write)")
    a = ap.parse_args()
    if a.write and a.limit is not None:
        raise SystemExit("--write needs the full coverage (no --limit)")
    parents = list(range(COVERAGE[0], COVERAGE[1] if a.limit is None else COVERAGE[0]+a.limit))
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        rows = list(pool.imap(_one, parents, chunksize=8))
    with open(a.out/"pair_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r)+"\n")
    summary = summarize(rows)
    summary["seconds"] = time.time()-t0
    (a.out/"pair_summary.json").write_text(json.dumps(summary, indent=1))
    flag = "  ALARM: branch reject share above the limit" if summary["alarm"] else ""
    print(f"branches: {summary['branches_rejected']}/{summary['branches_generated']} rejected "
          f"({100*summary['reject_share']:.2f}%), {summary['parents_with_redrawn_branch']} redrawn{flag}")
    if a.write:
        path = ROOT/"src/po_jepa/tabletop.py"
        src = path.read_text()
        new, k = BLOCK.subn(lambda m: m.group(1)+table_text(rows)+m.group(3), src)
        if k != 1:
            raise SystemExit("pair-table block not found")
        path.write_text(new)
        print("wrote", path)


if __name__ == "__main__":
    main()

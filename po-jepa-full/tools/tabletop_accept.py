"""TT6: post-generation acceptance of the tabletop sandbox (Jerry 2026-12-17 16:03 UTC; tabletop.accept).

Checks every trajectory id of the coverage (train family 0..7999 = every id a registered tabletop dataset uses, DATA8K
included; the held-out families 0..1999 = every id of the base counts 40..2000), writes one JSON line per trajectory and
a summary (reject share per family, alarm above tabletop.ACCEPT_MAX_REJECT, failing segments by length and reason, cut
segments counted only, the train / held-out pairs whose accepted attempts differ). With --write it rewrites the
<accept-table> block of src/po_jepa/tabletop.py (ACCEPT_COVERAGE, ACCEPT_RETRIES) from the result.

usage: python tools/tabletop_accept.py OUT_DIR [--workers 4] [--write] [--families train,ood_pair] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from po_jepa import tabletop as tt      # noqa: E402

COVERAGE = {"train": (0, 8000), "ood_pair": (0, 2000), "ood_count": (0, 2000), "ood_mass": (0, 2000),
            "ood_friction": (0, 2000)}
BLOCK = re.compile(r"(# <accept-table:begin>\n)(.*?)(# <accept-table:end>\n)", re.S)


def _one(job):
    tid, fam = job
    return tt.accept(tid, fam)


def summarize(rows: list[dict], coverage: dict) -> dict:
    out = {"rule": dict(sigma_px=tt.ACCEPT_SIGMA_PX, k=tt.ACCEPT_K, line_px=tt.accept_line_px(), after_ticks=tt.ACCEPT_AFTER,
                        readout=tt.ACCEPT_READOUT, max_reject=tt.ACCEPT_MAX_REJECT, max_attempts=tt.ACCEPT_MAX_ATTEMPTS,
                        retry_tag=tt.RETRY_TAG, min_command_ticks=tt.MIN_COMMAND_TICKS),
           "coverage": {f: list(v) for f, v in coverage.items()}, "families": {}}
    for fam in coverage:
        rs = [r for r in rows if r["family"] == fam]
        if not rs:
            continue
        rejected = sum(len(r["rejected"]) for r in rs)
        generated = len(rs)+rejected
        by_len, by_reason = {}, {}
        for r in rs:
            for rej in r["rejected"]:
                for s in rej["failing"]:
                    by_len[str(s["length"])] = by_len.get(str(s["length"]), 0)+1
                    by_reason[s["reason"]] = by_reason.get(s["reason"], 0)+1
        share = rejected/generated
        out["families"][fam] = dict(
            trajectories=len(rs), generated=generated, rejected=rejected, reject_share=share,
            alarm=bool(share > tt.ACCEPT_MAX_REJECT),
            trajectories_regenerated=sum(r["attempt"] > 0 for r in rs), max_attempt=max(r["attempt"] for r in rs),
            failing_segments_by_length=by_len, failing_segments_by_reason=by_reason,
            full_segments_accepted=sum(r["n_full"] for r in rs), cut_segments_accepted=sum(r["n_cut"] for r in rs),
            cut_below_line_counted_only=sum(r["n_cut_fail"] for r in rs),
            min_full_peak_px_accepted=min((r["min_full_peak_px"] for r in rs if r["min_full_peak_px"] is not None),
                                          default=None),
            first_attempt_rejected_ids=[r["trajectory_id"] for r in rs if r["attempt"] > 0])
    train = {r["trajectory_id"]: r["attempt"] for r in rows if r["family"] == "train"}
    out["pairs_with_different_attempts"] = {
        fam: sorted(r["trajectory_id"] for r in rows if r["family"] == fam and r["trajectory_id"] in train
                    and r["attempt"] != train[r["trajectory_id"]])
        for fam in coverage if fam != "train"}
    out["alarm"] = any(v["alarm"] for v in out["families"].values())
    return out


def table_text(rows: list[dict], coverage: dict) -> str:
    lines = ["ACCEPT_COVERAGE = {"]
    lines += [f'    "{f}": ({a}, {b}),' for f, (a, b) in coverage.items()]
    lines += ["}", "ACCEPT_RETRIES = {"]
    for fam in coverage:
        items = sorted((r["trajectory_id"], r["attempt"]) for r in rows if r["family"] == fam and r["attempt"] > 0)
        body = ", ".join(f"{t}: {a}" for t, a in items)
        lines.append(f'    "{fam}": {{{body}}},')
    lines.append("}")
    return "\n".join(lines)+"\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--families", default=",".join(COVERAGE))
    ap.add_argument("--limit", type=int, default=None, help="check only the first N ids per family (no --write)")
    a = ap.parse_args()
    fams = a.families.split(",")
    coverage = {f: COVERAGE[f] for f in fams}
    if a.write and (a.limit is not None or set(fams) != set(COVERAGE)):
        raise SystemExit("--write needs the full coverage (no --limit, all families)")
    jobs = [(t, f) for f in fams for t in range(*coverage[f])]
    if a.limit is not None:
        jobs = [(t, f) for f in fams for t in range(coverage[f][0], coverage[f][0]+a.limit)]
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        rows = list(pool.imap(_one, jobs, chunksize=8))
    with open(a.out/"accept_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r)+"\n")
    summary = summarize(rows, coverage)
    summary["seconds"] = time.time()-t0
    (a.out/"accept_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for fam, v in summary["families"].items():
        flag = "  ALARM: reject share above the limit, revisit the parameters" if v["alarm"] else ""
        print(f"{fam}: {v['rejected']}/{v['generated']} rejected ({100*v['reject_share']:.2f}%), "
              f"{v['trajectories_regenerated']} trajectories regenerated{flag}")
    if a.write:
        path = ROOT/"src/po_jepa/tabletop.py"
        src = path.read_text(encoding="utf-8")
        new, k = BLOCK.subn(lambda m: m.group(1)+table_text(rows, coverage)+m.group(3), src)
        if k != 1:
            raise SystemExit("accept-table block not found")
        path.write_text(new, encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()

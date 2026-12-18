"""V14-split: post-generation acceptance (Jerry 2026-12-17 16:03 UTC) of the five puck scenes on the production model:
TextbookPucks.generate_accepted per id, reject share = rejected attempts / generated attempts, per scene, on the training
distribution (training ids 0..n-1) and on the end-point corner (every coefficient at its training maximum; fresh dry-run ids
30700..). Each id has a 120 s guard (a timeout is written as a row). Per scene and box also the selection-bias cells
(textbook_m2.acceptance_cells: worst_cell, cell_alarm above 5 % in a cell of >= 50 members).
A failed id (timeout, retries exhausted) counts as one rejected generation: its true count is unknown, so the reject share
is a lower bound whenever failed_ids > 0 (the alarm is raised then anyway).

Usage: PYTHONPATH=src python tools/v14_split_accept.py OUT.json [n] [workers]
"""
import json
import signal
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v14_split_weakest_corner as W  # noqa: E402
from po_jepa.physlaw import experiments, learnability as LN, textbook_m2 as T  # noqa: E402

CORNER_BASE = experiments.BLOCKS["dry_run"].start+700


def one(args):
    name, box, i = args
    m = T.MODELS[name]
    tid = i if box == "train" else CORNER_BASE+i

    def alarm(*_):
        raise TimeoutError
    guard = hasattr(signal, "SIGALRM")             # POSIX only (Codex V14-split P2): no per-id time limit on Windows
    if guard:
        signal.signal(signal.SIGALRM, alarm); signal.alarm(120)
    t = time.time()
    try:
        _, sch, _, rep = m.generate_accepted(tid, params=None if box == "train" else W.corner(m))
        return {"scene": name, "box": box, "id": tid, "cls": sch.cls, **rep, "seconds": time.time()-t}
    except (TimeoutError, RuntimeError) as e:
        return {"scene": name, "box": box, "id": tid, "error": type(e).__name__+": "+str(e)[:120], "seconds": time.time()-t}
    finally:
        if guard:
            signal.alarm(0)


def summary(rows):
    out = {}
    for name in T.MODELS:
        for box in ("train", "corner"):
            rr = [r for r in rows if r["scene"] == name and r["box"] == box and "error" not in r]
            if not any(r["scene"] == name and r["box"] == box for r in rows):
                continue
            failed = sum(1 for r in rows if r["scene"] == name and r["box"] == box and "error" in r)
            rej = sum(len(r["rejected"]) for r in rr)+failed       # an id that failed (timeout, retries exhausted) counts as
            gen = len(rr)+rej                                      # one rejected generation at least (Codex V14-split P2)
            out[f"{name}/{box}"] = {"n": len(rr), "generated": gen, "rejected": rej, "reject_share": rej/gen,
                                    "alarm": rej/gen > LN.AcceptRule().max_reject or failed > 0, "failed_ids": failed,
                                    "wall": sum(f[3] == "wall" for r in rr for x in r["rejected"] for f in x["fail"]),
                                    "integrator": sum("error" in x for r in rr for x in r["rejected"]),
                                    "cut_fail": sum(r["cut_fail"] for r in rr),
                                    "errors": sum(1 for r in rows if r["scene"] == name and r["box"] == box and "error" in r)}
            cells = T.acceptance_cells(rr) if rr else {"worst_cell": None, "cell_alarm": True}
            out[f"{name}/{box}"].update({"worst_cell": cells["worst_cell"], "cell_alarm": cells["cell_alarm"], "cells": cells})
    return out


def main(out, n=300, workers=4):
    jobs = [(name, box, i) for name in T.MODELS for box in ("train", "corner") for i in range(n)]
    with Pool(workers) as pool:
        rows = list(pool.imap_unordered(one, jobs, chunksize=4))
    res = {"rows": rows, "summary": summary(rows)}
    Path(out).write_text(json.dumps(res, indent=1))
    for k, v in res["summary"].items():
        print(k, {a: b for a, b in v.items() if a != "cells"}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300, int(sys.argv[3]) if len(sys.argv) > 3 else 4)

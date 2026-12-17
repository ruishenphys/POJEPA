"""Post-generation acceptance (Jerry 2026-12-17 16:03 UTC) measured on the main scenes: reject shares of
learnability.generate_accepted at sigma = learnability.SIGMA_PX. Double well: production model (tools/dset_v14_visible.py),
registered v1.4 row, training box and end-point corner. Pendulum: the registered row is still the old rule (one-dimensional
torque stage pending), batched model of tools/dset_v14_core.py; shown as an example of the filter at work.

Usage: python tools/dset_v14_accept.py OUT.json [n]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dset_v14_core as C  # noqa: E402
import dset_v14_visible as V  # noqa: E402
from po_jepa.physlaw import learnability as LN  # noqa: E402


def main(out, n=2000):
    cases = {"double_well": ("double_well", V.dw_production()), "pendulum_slow_old_row": ("pendulum", C.pend_model(C.PEND_SLOW, **C.PEND_INIT))}
    res = {}
    for key, (system, model) in cases.items():
        for box, corner in (("train", None), ("end_point_corner", model.corner)):
            t = time.time()
            R = LN.generate_accepted(model, n, LN.AcceptRule(), seed=9100, corner=corner, schedule_system=system)
            a = R["acceptance"]
            res[f"{key}/{box}"] = a
            print(key, box, a["rejected"], "/", a["generated"], round(a["reject_share"], 4), "alarm" if a["alarm"] else "",
                  round(time.time()-t), "s", flush=True)
            Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)

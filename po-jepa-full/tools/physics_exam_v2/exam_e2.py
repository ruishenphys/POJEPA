"""Exam measurement chain (stage E2) for one judgement unit.

    python tools/physics_exam_v2/exam_e2.py --e2 <dir> --features-root <dir> --system kinematics STAGE [...]

Stages, in order (each skips outputs that already exist):
  bank          intervention bank per generator (1000 sequences, ids 13000-13999)
  windows       window tables of the validation, qualification, certification and test splits
  encode        encode true frames of the trajectories the chain needs into <features-root>/<generator>/ (ids the
                production encoder did not cover: by default the certification set; with --smoke everything)
  readers       R1 / R2 candidates / router / sigma, then the resolvability filter on every table
  obsmodel      observation model and pooled ARX (N5) per visible group
  refs          shortcuts and SAR / known-form per scored window (--split, --workers forks CPU processes)
  reads         render + encode + read every prediction and the oracle (--split; GPU encoder); V1c on certification
  slots         R2 qualification, certify.SlotInput per headline slot, assignment audit
  all           everything above in order (refs and reads on qualification, certification and test)

--smoke uses Budget.smoke_profile (few trajectories, small SAR and bank) and marks every output "smoke": true; with
--fake-encoder the tubelet_probe fake encoder replaces V-JEPA (CPU tests; never formal).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"src"))

from po_jepa.physics_exam_v2.e2 import audit as AU          # noqa: E402
from po_jepa.physics_exam_v2.e2 import constants as C       # noqa: E402
from po_jepa.physics_exam_v2.e2 import encode as EN         # noqa: E402
from po_jepa.physics_exam_v2.e2 import pipeline as P        # noqa: E402
from po_jepa.physics_exam_v2.e2 import slots as SL          # noqa: E402
from po_jepa.physics_exam_v2.e2.scenes import generator, generators_of  # noqa: E402

STAGES = ("bank", "windows", "encode", "readers", "obsmodel", "refs", "reads", "slots")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def needed_ids(e2, system, gen, which, budget=None):
    """Ids of generator `gen` over the system's scene codes and the named splits (ids.py: validation, qualification,
    certification, test, obs_fit, obs_check, arx; 'obs' = the last three)."""
    table = P.ids_table(e2, system, budget)
    which = [w for x in which for w in (("obs_fit", "obs_check", "arx") if x == "obs" else (x,))]
    return sorted({t for code, sp in table.items() if P._gen_of_code(code) == gen for w in which for t in sp[w]})


def encoder_of(a):
    return EN.Encoder(a.encoder, upstream_root=a.upstream_root, checkpoint=a.checkpoint, device=a.device,
                      fake=a.fake_encoder, batch=a.batch)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES+("all",))
    ap.add_argument("--e2", required=True)
    ap.add_argument("--features-root", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", default=None, help="refs / reads: one split (default: qualification, certification, test)")
    ap.add_argument("--encode-splits", default="certification",
                    help="encode: comma list of validation,qualification,certification,test,obs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encoder", default="vjepa21")
    ap.add_argument("--upstream-root", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--fake-encoder", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-trajectories", type=int, default=6)
    ap.add_argument("--smoke-k-sigma", type=float, default=None,
                    help="smoke only: resolvability multiplier (fake-encoder readers are too poor for K = 10)")
    a = ap.parse_args(argv)
    system = SL.unit_name(a.system)
    budget = C.Budget.smoke_profile(a.smoke_trajectories) if a.smoke else C.Budget.formal()
    if a.smoke_k_sigma is not None:
        if not a.smoke:
            ap.error("--smoke-k-sigma needs --smoke")
        from dataclasses import replace
        budget = replace(budget, k_sigma=a.smoke_k_sigma)
    if a.fake_encoder and not a.smoke:
        ap.error("--fake-encoder is for smoke runs only")
    stages = STAGES if a.stage == "all" else (a.stage,)
    splits = (a.split,) if a.split else ("qualification", "certification", "test")
    enc = None
    for st in stages:
        t0 = time.time(); log(f"== {st} ({system})")
        if st == "bank":
            P.stage_bank(a.e2, system, budget, log)
        elif st == "windows":
            P.stage_windows(a.e2, system, budget, log=log)
        elif st == "encode":
            enc = enc or encoder_of(a)
            which = tuple(P.SPLITS)+("obs",) if a.smoke else tuple(a.encode_splits.split(","))
            P.ids_table(a.e2, system, budget)
            for g in generators_of(system):
                ids = needed_ids(a.e2, system, g, which, budget)
                done = EN.encode_truth(g, ids, Path(a.features_root)/g, enc)
                log(f"encode {g}: {len(done)} new caches")
        elif st == "readers":
            P.stage_readers(a.e2, system, a.features_root, budget, a.device, log)
        elif st == "obsmodel":
            P.stage_obsmodel(a.e2, system, a.features_root, budget, log)
        elif st == "refs":
            for sp in [s for s in splits if s != "qualification"]:
                n = max(a.workers, 1)
                P.run_parallel(P.stage_refs, n, n, e2=a.e2, system=system, features_root=a.features_root, split=sp,
                               budget=budget, log=log)
        elif st == "reads":
            enc = enc or encoder_of(a)
            for sp in splits:
                P.stage_reads(a.e2, system, a.features_root, sp, enc, budget, log)
        elif st == "slots":
            SL.qualify(a.e2, system, budget, log)
            SL.build_slots(a.e2, system, budget, log)
            res = AU.audit(P.load_table(a.e2, system, "test", budget))
            P._json(P.unit_dir(a.e2, system)/"slots"/"audit.json", {"targets": res, **P._stamp(budget)})
            log(f"audit: {sum(r['ok'] for r in res.values())}/{len(res)} targets at or below chance + 0.02")
            cov = SL.coverage_counts(a.e2, system, budget)
            P._json(P.unit_dir(a.e2, system)/"slots"/"coverage.json", cov)
        log(f"== {st} done ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()

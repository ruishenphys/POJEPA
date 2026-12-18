"""WALLC2: golden SHA-256 of M2 forced_bodies trajectories with elastic disc-disc impacts, for tests/test_wallc2_disc_contact.py.
Run on the pre-WALLC2 tree (5b45348): python tools/wallc2_golden.py SRC_DIR OUT_JSON. Picks, in id order, the first trajectories
of the registered spec=1 strings (train, combo, n4; horizon 32 and 64) with at least one disc-disc impact (searching at most
MAX_IDS ids per row), so the bit-identity test exercises the pair branches that WALLC2 touches."""
import hashlib
import json
import sys

MAX_IDS = 1500

PICK = [("train", None, 32, 5), ("combo", None, 32, 2), ("train", "n4", 32, 4), ("train", None, 64, 3)]


def main(src, out):
    sys.path.insert(0, src)
    import numpy as np
    from po_jepa.physlaw import core, mechanics as M
    model = M.MODELS["forced_bodies"]
    rows = []
    for prand, shape, horizon, k in PICK:
        got, i = 0, 0
        while got < k and i < MAX_IDS:
            st = model.setup(i, prand, shape)
            u = core.expand(*core.commanded("forced_bodies", i, horizon), horizon)
            rec = {}
            states = model.trajectory(st, u, record=rec)
            hits = sum(e[1] == "collision" for e in rec["events"])
            if hits >= 1:
                rows.append({"id": i, "prand": prand, "shape": shape, "horizon": horizon, "collisions": hits,
                             "sha": hashlib.sha256(np.ascontiguousarray(states).tobytes()).hexdigest()})
                got += 1
            i += 1
    json.dump({"tree": "5b45348 (pre-WALLC2)", "rows": rows}, open(out, "w"), indent=1)
    print(len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

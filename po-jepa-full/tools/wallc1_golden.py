"""WALLC1: golden SHA-256 of law-audit disc trajectories with wall impacts, for tests/test_wallc1_wall_contact.py.
Run on the pre-WALLC1 tree (d14f3de): python tools/wallc1_golden.py SRC_DIR OUT_JSON. Picks, in id order, the first M2
forced_bodies (train, horizon 32 and 64) and M1 oscillator_net (train, quad) trajectories of the registered spec=1 strings with
at least one wall impact (searching at most MAX_IDS ids per row), so the bit-identity test exercises the wall branches."""
import hashlib
import json
import sys

MAX_IDS = 400

PICK = [("forced_bodies", "train", None, 32, 6), ("forced_bodies", "combo", None, 32, 2), ("forced_bodies", "train", None, 64, 3),
        ("oscillator_net", "train", None, 32, 3), ("oscillator_net", "train", "quad", 32, 2)]


def main(src, out):
    sys.path.insert(0, src)
    import numpy as np
    from po_jepa.physlaw import core, mechanics as M
    rows = []
    for system, prand, shape, horizon, k in PICK:
        model, got, i = M.MODELS[system], 0, 0
        while got < k and i < MAX_IDS:
            st = model.setup(i, prand, shape)
            u = core.expand(*core.commanded(system, i, horizon), horizon)
            rec = {}
            states = model.trajectory(st, u, record=rec)
            walls = sum(e[1] == "wall" for e in rec["events"])
            if walls >= 1:
                rows.append({"system": system, "id": i, "prand": prand, "shape": shape, "horizon": horizon, "walls": walls,
                             "sha": hashlib.sha256(np.ascontiguousarray(states).tobytes()).hexdigest()})
                got += 1
            i += 1
    json.dump({"tree": src, "rows": rows}, open(out, "w"), indent=1)
    print(len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

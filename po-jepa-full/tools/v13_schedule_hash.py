"""Print the v1.3 schedule hashes of tests/test_v14_core.py (actions rounded to 1e-9, 300 schedules, seeds (41, i)).
Run it at the base commit and at the head on the same machine: equal lines mean the v1.3 sequences are unchanged there."""
import hashlib

import numpy as np

from po_jepa.physlaw import schedule as S

SYSTEMS = ("double_well", "forced_bodies", "oscillator_net", "pendulum", "unequal_collisions", "van_der_pol")


def main():
    for system in SYSTEMS:
        h = hashlib.sha256()
        for i in range(300):
            sc = S.generate(system, np.random.Generator(np.random.PCG64(np.random.SeedSequence([41, i]))))
            h.update(np.ascontiguousarray(np.round(sc.u, 9)+0.).tobytes()); h.update(sc.cls.encode())
        print(system, h.hexdigest()[:16])


if __name__ == "__main__":
    main()

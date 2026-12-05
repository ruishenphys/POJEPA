"""LEVAL item 4 helper (run as a subprocess by tests/test_leval_ladder_eval.py, NOT collected by pytest): writes a
scale-tier painter job (`po_jepa_full`, tier 1m, the ladder's main structure dyadic / xavier / K16c / invb / be / paint)
with the code of ANOTHER tree (argv[1], e.g. the 95ccb7c export the ladder clones run), on the fake-encoder cache argv[2],
into argv[3]: calibration -> training -> test evaluation, exactly the calls of `run.py calibrate` and `run.py run`
(workflow.calibrate_weights, v7jobs.run_job), with two shrinkings that the reading side repeats bit for bit:
  - the protocol is cut to a few updates (TINY, same edit as tools/smoke_v7_cpu.py), so it runs on a CPU;
  - the test evaluation covers the grid-16 point queries at the training durations only (the windows of
    tools/action_check.py run), not the whole matrix.
The fake features are read as real (as the tests' `real` fixture). Prints the calibration file it wrote.
"""
import copy
import json
import os
from pathlib import Path
import sys

ENV = dict(PO_JEPA_PROTOCOL="v7", PO_JEPA_DATASET="van_der_pol:40", PO_JEPA_UPDATES="20000", PO_JEPA_SEED="1703",
           PO_JEPA_TEMPORAL_PARTITION="dyadic", PO_JEPA_READOUT_INIT="xavier", PO_JEPA_MODES="16",
           PO_JEPA_COMPLEMENT="shared", PO_JEPA_TIME_WEIGHT_SCALE="1", PO_JEPA_SPACE_WEIGHT_SCALE="1",
           PO_JEPA_SPECTRAL_CAP="none", PO_JEPA_DAMPING_FLOOR="0", PO_JEPA_READOUT_INVERSE="b", PO_JEPA_SEGMENT_TRUTH="0",
           PO_JEPA_BOUNDED_EXPANSION="be", PO_JEPA_SCALE="1m")
UPDATES = 4


def tiny(full):
    """The shrunk protocol (both sides apply this same edit to their own load_protocol)."""
    def load():
        c = copy.deepcopy(full())
        c["training"]["updates_per_condition"] = UPDATES
        c["loss"].update(lr_decay_updates=UPDATES, lr_warmup_updates=1, consistency_warmup_updates=1)
        c["validation"]["interval_updates"] = max(1, UPDATES//2)
        c["monitoring"].update(early_check_updates=10**9, consistency_interval=2)
        c["calibration"].update(pretrain_updates=2, batches=2)
        return c
    return load


def as_real(cache):
    original = cache._read_v7_cache

    def read(path, m, sha):
        m = copy.deepcopy(m)
        m["generation"].update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
                               encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                                        missing_keys=[], unexpected_keys=[]))
        return original(path, m, sha)
    cache._read_v7_cache = read


def main():
    tree, features, out = (Path(p).resolve() for p in sys.argv[1:4])
    os.environ.update(ENV)
    os.chdir(tree)
    sys.path.insert(0, str(tree/"src"))
    import torch
    from po_jepa.runtime import cache, checks, evaluation, v7jobs, workflow
    assert Path(checks.__file__).resolve().is_relative_to(tree), checks.__file__
    as_real(cache)
    checks.load_protocol = tiny(checks.load_protocol)
    build = evaluation.build_index
    evaluation.build_index = lambda: [q for q in build() if q.kind == "point" and q.grid_size == 16
                                      and q.duration_cycles in evaluation.TRAIN_TIMES]
    device = torch.device("cpu")
    workflow.calibrate_weights(features, out/"calibrate", device)
    v7jobs.run_job(features, out/"job", device, "po_jepa_full")
    print(json.dumps(dict(calibration=str(checks.v7_calibration_path()), job=str(out/"job"))))


if __name__ == "__main__":
    main()

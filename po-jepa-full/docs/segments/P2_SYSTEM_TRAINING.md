# P2: system-level training side (seg/P2-system-training)

Physics-system mixtures, per-scene training counts, the smoke tier, `--no-test-eval` for the learning curve and the
reserved seeds 1706 / 1707 (task sheet: `P2_remote_task.md`; review fixes: Codex P2-1 -> P2-fix1).

## Finalize inventory rule (multi-scene generators)

Coordinator decision (2026-12-20), consistent with seg/STAGE1-V3-jobs `docs/segments/STAGE1_V3.md` "Finalize inventory rule":

- The encoded training inventory of a multi-scene generator (M1 `oscillator_net`, M3 `unequal_collisions`) is the
  generator-order prefix of length N (a superset), where N is the smallest prefix that contains the first n_s ids of
  every scene s per `configs/splits/multi_scene_ids.json`. Generator order is `physlaw.textbook.train_ids`: 0..1599,
  then 100000...
- Validation and test are exactly the per-scene lists (the first m per scene in the smoke tier).
- Consumers (training, calibration, learning curve) select the exact per-scene subset from that inventory
  (`PO_JEPA_SCENE_TRAIN_COUNTS=<generator>/<scene>=n_s,...`; `runtime/data._v7_cache_metadata` checks that the subset
  is encoded and keys the run by exactly those ids); never fall back to the registry 2000 (1600-1799 / 1800-1999).
- The resolver for N is implemented once: `po_jepa.datasets.train_prefix_length(generator, {scene: n_s})` (None = every
  scene's whole table list). `tools/encode_v7.py --train-count N` on a multi-scene generator takes N as this prefix
  length (default: the prefix holding every scene's whole table list); finalize records the whole prefix
  (`train_count` = N in report.json). When an id is missing, the training-side check names the `--train-count` needed.
- One-scene generators are unchanged: `--train-count n` encodes `train_ids(n)`, the ids the training side uses.

## --no-test-eval

`run.py run/resume --no-test-eval` (PO_JEPA_NO_TEST_EVAL=1): the preflight checks only the train / validation
inventory; window reads check the cache for their own split only (a cache encoded with `--splits train,validation`
serves training); no held-out evaluation; `job.json` records `no_test_eval: true`. A resume inherits the flag from
the job it continues even when the resume command omits it.

## Seeds

1706 / 1707 are reserved for run / resume / evaluate / transfer, in `run.py` and in the subprocess entry
`python -m po_jepa.runtime.cli` alike; calibrate stays on 1703 (run.py).

## Transfer

`transfer_job` keeps the startup split overrides of the training dataset (table ids, training ids, smoke tier) on the
derived test dataset, so the transfer test population is the base dataset's.

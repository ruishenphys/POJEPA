"""PEXAM5: work-folder layout of the physics exam on per-trajectory-parameter (prand) data (spec §13).

- no --prand: <work>/<scene>/<enc> as before (PEXAM3), readers and features all there;
- --prand train|combo|extrap: the tier's own answers, reports and test features in <work>/<scene>-prand-<mode>/<enc>;
  the readers (probes/) and the fitting library's features (feat/lib_*, feat/train_*) live in the prand=train folder only
  (spec §13.2: readers are fitted once on the prand=train library, frozen and shared by the three tiers).
"""
from pathlib import Path

MODES = ("train", "combo", "extrap")
# dataset strings (the 2000-trajectory split: test 1800-1999, library 1600-1799); double well's drive range [1, 4] covers
# gain=4 (PRAND.md §3), so the prand scene has no gain knob
DATASETS = {"dw": "double_well~prand={m}:2000", "wave": "wave~prand={m}:2000"}
KNOBS = {"dw": "prand={m}", "wave": "prand={m}"}


def roots(work, scene, enc, prand):
    """-> (ROOT, LIB_ROOT): the tier's folder and the folder that holds the shared readers and library features."""
    if prand is None:
        r = Path(work) / scene / enc
        return r, r
    if prand not in MODES:
        raise ValueError(f"prand must be one of {MODES}")
    if scene not in DATASETS:
        raise ValueError(f"{scene} has no per-trajectory parameter table (prand is for {tuple(DATASETS)})")
    return Path(work) / f"{scene}-prand-{prand}" / enc, Path(work) / f"{scene}-prand-train" / enc


def main_reader(grid, prand, base_v8_failed, has_nz, frozen=None):
    """Which reader reads this grid's answers (spec §11.9, §13.2; Codex PEXAM5 #1).
    No prand / prand=train (ID): the formal linear reader linear_<grid>; when its V8 fails and the answers hold the nz reader,
    linear_<grid>nz. combo / extrap: the ID tier's choice `frozen` (report3 V8[grid]["main_reader"] of prand=train), whatever
    this tier's own V8 says - the three tiers must be read by the same reader; no fallback to the other reader."""
    names = (f"linear_{grid}", f"linear_{grid}nz")
    if prand in ("combo", "extrap"):
        if frozen not in names:
            raise ValueError(f"prand={prand}: the main reader of grid {grid} must be the one chosen on prand=train, got {frozen!r}")
        return frozen
    if frozen is not None:
        raise ValueError("a frozen reader choice is only for prand=combo / extrap")
    return names[1] if (base_v8_failed and has_nz) else names[0]


def reader_fingerprint(rep3):
    """The reader evidence of a score report (report3): per grid, which reader read the answers, with which weights, and
    whether the answers file itself recorded those weights (Codex PEXAM5-fix1 #1, #2). Carried into report4 and report5."""
    return {g: dict(main_reader=rep3["V8"][g]["main_reader"], sha256=rep3["V8"][g].get("main_reader_sha256"),
                    answers_weights_bound=bool(rep3["V8"][g].get("answers_weights_bound", False))) for g in ("fine", "coarse")}


def check_same_readers(fingerprints):
    """fingerprints: {tier: reader_fingerprint}. Spec §13.2: the three tiers are read by the same reader with the same weights.
    Raises ValueError naming the first mismatch (a stale report of one tier after the ID choice changed, refitted weights)."""
    if "train" not in fingerprints:
        raise ValueError("the prand=train (ID) tier is missing")
    ref = fingerprints["train"]
    for m, fp in fingerprints.items():
        for g in ("fine", "coarse"):
            a, b = ref[g], fp[g]
            if a["sha256"] is None or b["sha256"] is None:
                raise ValueError(f"prand={m}, grid {g}: the report has no reader weight fingerprint; redo the score of this tier")
            if (a["main_reader"], a["sha256"]) != (b["main_reader"], b["sha256"]):
                raise ValueError(f"prand={m}, grid {g}: read by {b['main_reader']} ({b['sha256'][:12]}), but the ID tier uses "
                                 f"{a['main_reader']} ({a['sha256'][:12]}); redo the score and tiers of prand={m}")


def check_answers_weights(recorded, reader, current_sha, prand, allow_unbound):
    """Were these answers read with the reader weights that are on disk now (Codex PEXAM5-fix1 #2)?
    recorded: the answers file's {reader: sha256} written when the answers were generated, or None for answers made before the
    fingerprint existed. -> True (bound and equal) / False (no fingerprint, accepted). Raises ValueError when the fingerprints
    differ, or when a prand answers file has none and allow_unbound is not set (regenerate the answers)."""
    if recorded is None:
        if prand is not None and not allow_unbound:
            raise ValueError(f"the answers file does not record the reader weights it was read with ({reader}); regenerate the "
                             f"answers (or pass --allow-unbound-answers: the report then says the weights are not bound)")
        return False
    if recorded.get(reader) is None or recorded[reader] != current_sha:
        raise ValueError(f"the answers were read with other weights of {reader} than the file on disk now "
                         f"({str(recorded.get(reader))[:12]} vs {str(current_sha)[:12]}); regenerate the answers")
    return True

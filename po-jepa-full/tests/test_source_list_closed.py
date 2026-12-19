"""SRCLIST (2026-12-16): the training source list is closed under direct imports.

Evaluation: unified-plan/stage-plan/2026-12-16_source-list-gap-evaluation.md (project folder). Every po_jepa file that a
file of `comparison.consumer_sources()` (v7) imports directly is either in the list itself or exempted below with the
reason why a change of it cannot change a training number unnoticed. A new import of an unlisted file fails this test:
add the file to the list (runtime/data.consumer_sources or runtime/comparison.consumer_sources) or exempt it with a reason.
"""
import ast
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"src"
sys.path.insert(0, str(SRC))
from po_jepa.runtime import cache, checks, comparison, data, training  # noqa: E402

ADDED = ("src/po_jepa/spectral_backends.py", "src/po_jepa/coarse_code.py", "src/po_jepa/runtime/resume.py",
         "src/po_jepa/droid/poses.py")
DATA = ("data generation only: frames, states and controls are pinned by the feature manifests (frame / feature digests, "
        "generator_source_sha256), not by the training source list")
ENCODE = ("encode time only (tools/encode_v7.py and the online encoders): pinned by the manifest's generator_source_sha256 "
          "and the registered weights SHA; training reads finished features")
ORCHESTRATION = "orchestration (which phases run, environment and resource checks); no arithmetic on features or losses"
EXEMPT = {
    "src/po_jepa/camera.py": DATA, "src/po_jepa/new_systems.py": DATA, "src/po_jepa/second_order.py": DATA,
    "src/po_jepa/tabletop.py": DATA, "src/po_jepa/timing.py": DATA, "src/po_jepa/variants.py": DATA,
    "src/po_jepa/native_encoder.py": ENCODE, "src/po_jepa/tubelet_probe.py": ENCODE, "src/po_jepa/vjepa21.py": ENCODE,
    "src/po_jepa/runtime/evaluation.py": "evaluation, registered separately in every result (evaluation_source_sha256)",
    "src/po_jepa/runtime/workflow.py": ORCHESTRATION, "src/po_jepa/runtime/environment.py": ORCHESTRATION,
    "src/po_jepa/runtime/resources.py": ORCHESTRATION,
    "src/po_jepa/runtime/long_cache.py": "reader of the long-horizon test features (evaluation only), checked by its own manifest rules",
    "src/po_jepa/__init__.py": "package marker", "src/po_jepa/runtime/__init__.py": "package marker",
    # DSET3-fix1: systems.py reaches the law-system package (DSET1 law systems, DSET3 schedule=v13 action protocols); data
    # generation only, and schedule.py is also in the encode manifest's generator_source_sha256 under schedule=v13
    "src/po_jepa/physlaw/core.py": DATA, "src/po_jepa/physlaw/time_index.py": DATA, "src/po_jepa/physlaw/schedule.py": DATA,
    "src/po_jepa/physlaw/__init__.py": "package marker",
    # V14-integ: systems.py reaches the v1.4 dataset path of the law systems (spec=4); data generation only, and the file is in
    # the encode manifest's generator_source_sha256 under spec=4 (tools/encode_v7.LAW_V14_SOURCES)
    "src/po_jepa/physlaw/v14_dataset.py": DATA,
    # V14-integ-dyn: systems.py reaches the v1.4 main-scene path (schedule=v14) and its acceptance; data generation
    # only, and these files are in the encode manifest's generator_source_sha256 under schedule=v14 (encode_v7.MAIN_V14_SOURCES)
    "src/po_jepa/v14_scenes.py": DATA,
}


def _module_file(parts):
    path = SRC.joinpath(*parts)
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py")
    return path/"__init__.py" if (path/"__init__.py").is_file() else None


def direct_imports(path: Path) -> set[str]:
    """po_jepa files imported anywhere in `path` (module level or inside functions), as repository-relative names."""
    package = path.relative_to(SRC).with_suffix("").parts[:-1]
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            candidates = [tuple(a.name.split(".")) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = tuple(node.module.split(".")) if node.module else ()
            if node.level:
                base = package[:len(package)-(node.level-1)] + base
            candidates = [base, *[base+(a.name,) for a in node.names]]
        else:
            continue
        for parts in candidates:
            if parts and parts[0] == "po_jepa" and (file := _module_file(parts)) is not None:
                found.add(file.relative_to(ROOT).as_posix())
    return found


@pytest.fixture
def v7(monkeypatch):
    monkeypatch.setenv(checks.PROTOCOL_ENV, "v7")


def test_scanner_sees_relative_and_function_level_imports():
    found = direct_imports(SRC/"po_jepa/spectral.py")
    assert "src/po_jepa/spectral_backends.py" in found                      # `from . import spectral_backends` inside a function
    assert "src/po_jepa/droid/poses.py" in direct_imports(SRC/"po_jepa/ac_baseline.py")   # `from .droid.poses import ...`
    assert "src/po_jepa/runtime/resume.py" in direct_imports(SRC/"po_jepa/runtime/comparison.py")


def test_training_source_list_is_closed_under_direct_imports(v7):
    listed = comparison.consumer_sources()
    unlisted = {}
    for name in listed:
        for imported in direct_imports(ROOT/name):
            if imported not in listed:
                unlisted.setdefault(imported, []).append(name)
    assert set(unlisted) == set(EXEMPT), (sorted(set(unlisted) - set(EXEMPT)), sorted(set(EXEMPT) - set(unlisted)))
    assert all(reason.strip() for reason in EXEMPT.values()) and not set(EXEMPT) & set(listed)


def test_the_four_numeric_files_are_listed(v7):
    listed = comparison.consumer_sources()
    for name in ADDED:
        assert listed[name] == cache.file_sha(ROOT/name)
    assert {"src/po_jepa/spectral_backends.py", "src/po_jepa/coarse_code.py"} <= set(data.consumer_sources())


def test_train_step_refuses_provenance_without_spectral_backends():
    """Same rule as update_cache (SPEED1 P2): dropping the file from source_files_sha256 is refused."""
    from test_training import e06_provenance
    provenance = e06_provenance()
    name = "src/po_jepa/spectral_backends.py"
    assert name in provenance["source_files_sha256"]
    training._provenance(provenance)
    trimmed = dict(provenance, source_files_sha256={k: v for k, v in provenance["source_files_sha256"].items() if k != name})
    with pytest.raises(ValueError, match="participating own sources"):
        training._provenance(trimmed)


def test_droid_training_sources_keep_spectral_backends():
    from po_jepa.droid import batches
    assert "src/po_jepa/spectral_backends.py" in batches.SHARED_MODEL_SOURCES

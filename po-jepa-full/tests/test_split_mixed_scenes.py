"""SPLIT-mixed (Jerry 2026-12-20 01:06 UTC, option 丙): every scene of a multi-scene generator gets 1600 / 200 / 200 ids."""
from collections import Counter

import pytest

from po_jepa.physlaw import experiments as E
from po_jepa.physlaw import textbook as T


def test_blocks_are_disjoint_and_registered():
    names = list(E.BLOCKS)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            assert not set(E.BLOCKS[a]) & set(E.BLOCKS[b]), (a, b)
    assert E.BLOCKS["validation_extension"] == range(200000, 210000)
    assert E.BLOCKS["test_extension"] == range(210000, 220000)
    assert T.MULTI_SCENE == ("unequal_collisions", "oscillator_net")


def test_split_orders_and_split_of():
    v, t = T.split_order("validation"), T.split_order("test")
    assert v[:200] == tuple(range(1600, 1800)) and v[200] == 200000 and len(v) == 10200
    assert t[:200] == tuple(range(1800, 2000)) and t[200] == 210000
    assert T.split_order("train") == T.train_ids(T.MAX_TRAIN)
    assert T.split_of(200000) == "validation" and T.split_of(219999) == "test" and T.split_of(150000) == "train"
    with pytest.raises(ValueError):
        T.split_of(220000)
    assert not set(T.split_order("train")) & set(v) | set(T.split_order("train")) & set(t)


def test_one_scene_generators_keep_their_ids():
    assert T.scene_ids("projectile", None, "train") == tuple(range(1600))
    assert T.scene_ids("projectile", None, "validation") == tuple(range(1600, 1800))
    assert T.scene_ids("projectile", None, "test", 5) == tuple(range(1800, 1805))
    assert T.scene_ids("projectile", None, "train", 1601)[-1] == 100000
    with pytest.raises(ValueError):
        T.scene_ids("unequal_collisions", None, "train")
    with pytest.raises(ValueError):
        T.scene_ids("unequal_collisions", "many_disc", "train")


def test_mixed_scene_ids_with_a_synthetic_label():
    label = lambda t: ("two_disc", "wall_return", "three_disc", "spin_friction")[t*7 % 11 % 4]     # noqa: E731
    small = T.scene_ids("unequal_collisions", "wall_return", "validation", 50, label)
    full = T.scene_ids("unequal_collisions", "wall_return", "validation", None, label)
    assert len(full) == 200 and full[:50] == small and all(label(x) == "wall_return" for x in full)
    assert any(x >= 200000 for x in full)                       # continues in the extension block
    tr = T.scene_ids("unequal_collisions", "two_disc", "train", None, label)
    assert len(tr) == 1600 and all(T.split_of(x) == "train" for x in tr)
    with pytest.raises(ValueError, match="only"):
        T.scene_ids("unequal_collisions", "two_disc", "validation", 200, lambda t: "three_disc")


def test_m3_validation_scenes_from_simulation():
    # the real accepted labels: every M3 training scene reaches 200 validation ids, all distinct across scenes
    ids = {s: T.scene_ids("unequal_collisions", s, "validation") for s in ("two_disc", "wall_return", "three_disc",
                                                                          "spin_friction")}
    assert all(len(v) == 200 for v in ids.values())
    seen = Counter(x for v in ids.values() for x in v)
    assert max(seen.values()) == 1
    assert max(max(v) for v in ids.values()) < 200000+1000

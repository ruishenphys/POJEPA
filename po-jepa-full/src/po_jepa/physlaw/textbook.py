"""Textbook catalog of the classical-mechanics physics framework (dataset spec v1.4, Jerry 2026-12-17 11:32 UTC, option 甲):
physics systems ordered by the chapters of OpenStax University Physics Vol. 1, each system's scenes ordered from simple to
complex, and the per-scene split rule (2000 trajectories per scene, extendable by training ids only).

Plan: project folder unified-plan/scene-ladder/2026-12-17_textbook-order-proposal.md §2; spec draft
unified-plan/physics-dataset/2026-12-17_physics-dataset-spec-v14-draft.md §4, §7. Naming (collaboration rules §8): physics
framework -> physics system -> scene. The textbook position of a system is a sort key written into the metadata, not a new level.

Metadata fields (agreed with the V14-new thread, 2026-12-17): "physics_system" (English system name), "system_order" (textbook
order key of the system, 1-based), "scene_order" (position of the scene inside its system, simple to complex, 1-based).
Generator names are code identifiers (random-stream namespaces, physlaw.core.ORDER) and never change; the catalog only says
where each generator sits.
"""
from dataclasses import dataclass

from . import experiments

# ———————————————————— physics systems in textbook order (classical mechanics) ————————————————————
# (system, order, textbook chapters, short description). Chapters 1, 2, 12, 14, 17 are not systems (plan §1, self-decided there).
SYSTEMS = (
    ("kinematics", 1, "3-4", "motion with a given acceleration: x = x0 + v0 t + a t^2 / 2"),
    ("newton", 2, "5-6", "forces: a = F / m, kinetic and static friction"),
    ("energy", 3, "7-8", "work and energy: potential and kinetic energy exchange"),
    ("collisions", 4, "9", "linear momentum and collisions"),
    ("rotation", 5, "10-11", "fixed-axis rotation and rolling"),
    ("gravitation", 6, "13", "gravitation and orbits"),
    ("vibration", 7, "15", "oscillations"),
    ("waves", 8, "16", "waves"),
    ("sandbox", 9, "-", "the MuJoCo tabletop sandbox: combinations of the above"),
    ("beyond_textbook", 10, "-", "beyond the introductory textbook: overdamped double well and others"),
)
SYSTEM_ORDER = {name: order for name, order, _, _ in SYSTEMS}


@dataclass(frozen=True)
class Scene:
    """One catalog row. generator: the physlaw / systems generator name (random-stream namespace); owner: the segment that
    implements it. first_batch: part of the first batch of 16 training scenes (plan §4 甲) or the Stage 1 main scenes.
    scene: for a generator that holds several training scenes (M1 topologies, M3 scenes), the scene name inside it (the
    suffix of its generator_scene_id); None for a one-scene generator."""
    system: str
    scene_order: int
    generator: str
    title: str
    owner: str
    first_batch: bool = True
    scene: str | None = None


# First batch (plan §2, §4 甲). Rows of other segments are listed so the order is in one place; their generators live elsewhere.
SCENES = (
    Scene("kinematics", 1, "tilt_single_puck", "one puck on a tilting table: constant velocity when level, constant "
          "acceleration when tilted", "V14-split"),
    Scene("kinematics", 2, "projectile", "projectile in side view (gravity down, the action is an extra push)", "V14-new"),
    Scene("kinematics", 3, "tilt_many_pucks", "2-3 pucks under one tilt: the acceleration does not depend on mass", "V14-split"),
    Scene("newton", 1, "push_single_puck", "push one puck: a = F / m; with friction it slides to a stop", "V14-split"),
    Scene("newton", 2, "push_all_pucks", "the same force on 2-3 pucks: a proportional to 1 / m", "V14-split"),
    Scene("newton", 3, "push_one_puck_of_many", "push only one of 2-3 pucks: the force acts on the pushed body only",
          "V14-split"),
    # V14-integ (2026-12-18): the collisions and vibration rows of plan §2 (table rows 4 and 7), so that every v1.4 dataset
    # string carries its catalog fields. M1 and M3 are one generator with several scenes (scene = the generator_scene_id
    # suffix); pendulum and bouncing_balls are the Stage 1 main scenes (datasets.SYSTEMS, not physlaw.core.ORDER), listed for
    # their position only (their v1.4 dataset strings are the next integration stage).
    Scene("collisions", 1, "unequal_collisions", "two discs collide", "V14-collide-table", scene="two_disc"),
    Scene("collisions", 2, "unequal_collisions", "a disc bounces off the wall and collides again", "V14-collide-table",
          scene="wall_return"),
    Scene("collisions", 3, "unequal_collisions", "three discs collide", "V14-collide-table", scene="three_disc"),
    Scene("collisions", 4, "bouncing_balls", "a few balls in a box (Stage 1 main scene)", "V14-collide-table"),
    Scene("collisions", 5, "unequal_collisions", "collision with tangential friction and spin (M3b)", "V14-collide-table",
          scene="spin_friction"),
    # V14-rotation (2026-12-19, Jerry 12:52 UTC card option 乙): the rotation system enters the first batch with two scenes;
    # the rolling bowl (second batch) will be its third.
    Scene("rotation", 1, "fixed_axis_wheel", "a motor-driven wheel on a fixed axle: tau = I alpha with bearing damping",
          "V14-rotation"),
    Scene("rotation", 2, "rolling_incline", "a cylinder rolling on a straight incline between two stops: v = omega r and "
          "slipping", "V14-rotation"),
    Scene("vibration", 1, "spring_oscillator", "a disc tied to a peg by one spring", "V14-new"),
    Scene("vibration", 2, "pendulum", "pendulum (Stage 1 main scene)", "V14-pend-torque"),
    Scene("vibration", 3, "oscillator_net", "two discs, one spring (M1 dumbbell, enlarged geometry)", "V14-m1",
          scene="dumbbell"),
    Scene("vibration", 4, "open_chain", "three discs, two springs, push on an end disc", "V14-new"),
    Scene("vibration", 5, "oscillator_net", "spring triangle (M1 triangle, enlarged geometry)", "V14-m1", scene="triangle"),
)
SCENE_OF = {s.generator: s for s in SCENES if s.scene is None}            # one-scene generators
SCENE_OF_PAIR = {(s.generator, s.scene): s for s in SCENES}                # every row: (generator, scene or None)
# Held-out scenes of a multi-scene generator (shape knob): they belong to the generator's system but have no place in the
# simple-to-complex order (scene_order None, held_out True in the metadata).
HELD_OUT = {("oscillator_net", "quad"): "vibration", ("oscillator_net", "pentagon"): "vibration",
            ("unequal_collisions", "many_disc"): "collisions"}


def catalog_meta(generator: str, scene: str | None = None) -> dict:
    """The three catalog metadata fields of a generator (setup.meta and the per-trajectory manifest). scene: the scene inside a
    multi-scene generator (M1 topology, M3 scene); a held-out scene gets its system, scene_order None and held_out True."""
    if (generator, scene) in HELD_OUT:
        system = HELD_OUT[generator, scene]
        return {"physics_system": system, "system_order": SYSTEM_ORDER[system], "scene_order": None, "held_out": True}
    if (generator, scene) not in SCENE_OF_PAIR:
        raise ValueError(f"{(generator, scene)!r} is not in the textbook catalog: {tuple(SCENE_OF_PAIR)}")
    s = SCENE_OF_PAIR[generator, scene]
    return {"physics_system": s.system, "system_order": SYSTEM_ORDER[s.system], "scene_order": s.scene_order}


def scenes_of(system: str) -> tuple:
    """The scenes of a physics system, simple to complex."""
    if system not in SYSTEM_ORDER:
        raise ValueError(f"unknown physics system {system!r}")
    return tuple(sorted((s for s in SCENES if s.system == system), key=lambda s: s.scene_order))


def ordered() -> tuple:
    """Every catalog scene in textbook order: system order, then scene order."""
    return tuple(sorted(SCENES, key=lambda s: (SYSTEM_ORDER[s.system], s.scene_order)))


# ———————————————————— per-scene split (spec v1.4 §4: 2000 per scene, 1600 / 200 / 200, extendable) ————————————————————
BASE_COUNT = 2000
TRAIN = experiments.BLOCKS["train"]                     # 0..1599
VALIDATION = experiments.BLOCKS["validation"]           # 1600..1799, fixed for every training size
TEST = experiments.BLOCKS["test"]                       # 1800..1999, fixed for every training size
EXTENSION = experiments.BLOCKS["train_extension"]       # 100000.. : extra training ids only (learning curve says "more")
MAX_TRAIN = len(TRAIN)+len(EXTENSION)
VALIDATION_EXTENSION = experiments.BLOCKS["validation_extension"]   # 200000.. : multi-scene generators only
TEST_EXTENSION = experiments.BLOCKS["test_extension"]               # 210000.. : multi-scene generators only
# per-scene split sizes (spec v1.4 §4); a multi-scene generator gives each of its scenes these counts (SPLIT-mixed)
SCENE_SPLIT = {"train": len(TRAIN), "validation": len(VALIDATION), "test": len(TEST)}
MULTI_SCENE = tuple(dict.fromkeys(s.generator for s in SCENES if s.scene is not None))   # oscillator_net, unequal_collisions


def train_ids(n_train: int = len(TRAIN)) -> tuple:
    """The first n_train training ids of a scene: 0..1599, then 100000, 100001, … A smaller training set is always a prefix of
    a larger one, so models trained on different sizes see nested data and are scored on the same validation / test ids
    (the DATA8K rule of datasets.EXTENDED). The ids 2000–3999 and 10000–40199 are taken by certification and the v1.3 blocks
    (experiments.BLOCKS), hence the jump."""
    if type(n_train) is not int or not 1 <= n_train <= MAX_TRAIN:
        raise ValueError(f"n_train must be an int in [1, {MAX_TRAIN}]")
    head = range(TRAIN.start, TRAIN.start+min(n_train, len(TRAIN)))
    tail = range(EXTENSION.start, EXTENSION.start+max(n_train-len(TRAIN), 0))
    return tuple(head)+tuple(tail)


def split_order(split: str) -> tuple:
    """The id order of a split, from which a scene takes a prefix (SPLIT-mixed, Jerry 2026-12-20 01:06 UTC option 丙):
    train = train_ids order (0..1599, then 100000..), validation = 1600..1799 then 200000..209999, test = 1800..1999 then
    210000..219999. A one-scene generator only ever reads the first 1600 / 200 / 200 (its ids are unchanged); a scene of a
    multi-scene generator takes the first ids of the order whose accepted trajectory is that scene (scene_ids)."""
    if split == "train":
        return train_ids(MAX_TRAIN)
    if split == "validation":
        return tuple(VALIDATION)+tuple(VALIDATION_EXTENSION)
    if split == "test":
        return tuple(TEST)+tuple(TEST_EXTENSION)
    raise ValueError(f"split must be train, validation or test, got {split!r}")


def accepted_scene(generator: str, trajectory_id: int) -> str:
    """Scene (generator_scene_id suffix) of a multi-scene generator's accepted trajectory (simulation; physlaw.v14_dataset).
    The accepted attempt counts: a rejected attempt regenerates the trajectory and may draw another scene."""
    from . import v14_dataset
    sid = v14_dataset.accepted(generator, int(trajectory_id), "train", None).setup.meta.get("generator_scene_id")
    g, sep, scene = str(sid).partition("/")
    if g != generator or not sep:
        raise ValueError(f"{generator} id {trajectory_id}: generator_scene_id {sid!r}")
    return scene


def scene_ids(generator: str, scene: str | None, split: str, n: int | None = None, label_of=None) -> tuple:
    """The ids of one scene in one split, in split_order (nested: a smaller n is a prefix of a larger n).
    One-scene generator (scene None): the first n of split_order (train_ids(n), 1600..1600+n-1, 1800..1800+n-1).
    Scene of a multi-scene generator: the first n ids of split_order whose accepted scene is `scene`; label_of(id) -> scene
    (default accepted_scene by simulation; callers holding encoded manifests may pass a reader of
    controls.schedule.generator_scene_id, which is the same accepted label). n defaults to SCENE_SPLIT[split]."""
    n = SCENE_SPLIT[split] if n is None else n
    order = split_order(split)
    if type(n) is not int or not 1 <= n <= len(order):
        raise ValueError(f"n must be an int in [1, {len(order)}]")
    if scene is None:
        if generator in MULTI_SCENE:
            raise ValueError(f"{generator} draws its scene per trajectory: name the scene")
        return order[:n]
    if (generator, scene) not in SCENE_OF_PAIR:
        raise ValueError(f"{(generator, scene)!r} is not a catalog training scene")
    label_of = label_of or (lambda t: accepted_scene(generator, t))
    out = []
    for t in order:
        if label_of(t) == scene:
            out.append(t)
            if len(out) == n:
                return tuple(out)
    raise ValueError(f"{generator}/{scene}: only {len(out)} of {n} {split} ids in the registered blocks")


def count_to_train(count: int) -> int:
    """Total trajectories of a scene (>= 2000) -> training trajectories: validation and test stay 200 + 200."""
    if type(count) is not int or count < BASE_COUNT:
        raise ValueError(f"a scene has at least {BASE_COUNT} trajectories")
    return count-len(VALIDATION)-len(TEST)


def split_of(trajectory_id: int) -> str:
    """train (0..1599 and the extension block), validation (1600..1799, and 200000.. for the scenes of a multi-scene generator)
    or test (1800..1999, and 210000..). Any other id is not a dataset
    trajectory of a scene (certification, exam check, experiment groups, … have their own blocks in experiments.BLOCKS)."""
    if type(trajectory_id) is not int:
        raise ValueError("trajectory ids are ints")
    if trajectory_id in TRAIN or trajectory_id in EXTENSION:
        return "train"
    if trajectory_id in VALIDATION or trajectory_id in VALIDATION_EXTENSION:
        return "validation"
    if trajectory_id in TEST or trajectory_id in TEST_EXTENSION:
        return "test"
    raise ValueError(f"id {trajectory_id} is not a dataset trajectory of a scene (block {experiments.block_of(trajectory_id)})"
                     if any(trajectory_id in r for r in experiments.BLOCKS.values())
                     else f"id {trajectory_id} is in no registered block")

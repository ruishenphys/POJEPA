"""Stage 1 job table v3: five classical-mechanics systems (kinematics, Newton, collisions, rotation, vibration), the double-well
additional unit and the tabletop sandbox formal runs (segment P6 / P6b, 2026-12-20; docs/segments/STAGE1_V3.md).

Only writes command lines; it changes no training, evaluation or exam code. One table per stage:

  python tools/make_stage1_v3_jobs.py --stage pin      > jobs-s1v3-0-pin.txt
  python tools/make_stage1_v3_jobs.py --stage encode   > jobs-s1v3-1-encode.txt
  python tools/make_stage1_v3_jobs.py --stage lc       > jobs-s1v3-2-lc.txt          # learning curve, round 1
  python tools/make_stage1_v3_jobs.py --stage lc-next --lc-decisions DIR > jobs-s1v3-2b-lc-next.txt   # repeat until complete
  python tools/make_stage1_v3_jobs.py --stage encode-final --lc-decisions DIR > jobs-s1v3-3-encode-final.txt
  python tools/make_stage1_v3_jobs.py --stage reference --lc-decisions DIR > jobs-s1v3-3b-reference.txt
  python tools/make_stage1_v3_jobs.py --stage exam-cert > jobs-s1v3-4-exam-cert.txt  # E2 + certification, before any answer
  python tools/make_stage1_v3_jobs.py --stage train --lc-decisions DIR > jobs-s1v3-5-train.txt
  python tools/make_stage1_v3_jobs.py --stage collapse --lc-decisions DIR > jobs-s1v3-6-collapse.txt
  python tools/make_stage1_v3_jobs.py --stage answer --lc-decisions DIR > jobs-s1v3-7-answer.txt
  python tools/make_stage1_v3_jobs.py --stage judge    > jobs-s1v3-8-judge.txt
  python tools/make_stage1_v3_jobs.py --stage pack     > jobs-s1v3-9-pack.txt
  python tools/make_stage1_v3_jobs.py --write-manifest DIR                         # execution manifest (protocol lock)

  Add --profile smoke for the end-to-end smoke version (small counts, few updates, one seed, separate result roots; the formal
  configuration, constants and manifest are unchanged). Add --blocks to choose manifest blocks, --reserve for replacement
  seeds named by the collapse table, --threads N to cap CPU threads per process, --draft to print lines that wait for
  unmerged interfaces as '# PENDING[...]' comments instead of failing.

Sources of every number (change them in the cited document first):
- systems, scenes and their order: po_jepa.physlaw.textbook.SCENES (first batch), the four-systems prereg
  (unified-plan/stage-plan/2026-12-17_classical-four-systems-supplementary-prereg.md) section 1.1 and amendment 6 (rotation);
  double well: the 2026-12-16 Stage 1 prereg (additional unit, judged by its section 12, not in the five-system families).
- arms, seeds, tier, steps: four-systems prereg section 1.3 (LF-full and TF x 1703-1705, 3m, 20000 updates); JEPA-WM and
  DINO-WM at the same tier are required arms (Jerry 2026-12-20 00:49 UTC); LF-no-consistency and TF+consistency form the
  optional 2x2 block (compute request 2026-12-20 Optional 1).
- compute-contingency order: Jerry 2026-12-20 (JEPA-WM and DINO-WM at the same tier are required and are never dropped;
  first drop the tabletop block, then cut the WM baselines' seeds to 1703 only, last the optional 2x2 block), replacing the
  prereg section 1.3 order "JEPA-WM first". Kept from section 1.3: never LF-full or TF (all three seeds), systems K, N, O, C.
  Self-chosen here: R after O and before C, the double-well unit last; TF keeps three seeds (primary contrast).
- replacement seeds: Stage 1 prereg v1.1 section 8.2.4 (comparator arms only, 1706 then 1707, collapse line 0.01 on the
  validation split).
- tabletop formal runs: Jerry 2026-12-20 00:47 UTC card option 乙 (LF-full + TF, 3m, seeds 1703-1705, 20000 updates; identity
  evaluation; test split and four held-out families; v7 windows, no 32-tick context; descriptive only), document
  unified-plan/stage1-readiness/p6b-tabletop-formal/2026-12-20_tabletop-formal-experiment-set.md.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT/"src"))
from po_jepa.physlaw import textbook  # noqa: E402


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"s1v3_{name}", TOOLS/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


msv = _tool("make_small_validation_jobs")     # tier flags and method-flag pins of the scale ladder (no torch import)

# ---------------------------------------------------------------- interfaces that are not merged yet
# Printed at the head of draft tables, which go to external machines: English only. Remove a key when its interface is merged
# and the tests in tests/test_stage1_v3_jobs.py pass against it.
PENDING = {
    "P2-MIX-EXT": "a per-scene count above 1600 for a scene of a mixed generator (unequal_collisions, oscillator_net): the "
                  "P2 split table configs/splits/multi_scene_ids.json lists 1600 training ids per scene and "
                  "datasets.train_prefix_length refuses more (no per-scene extension ids beyond the table)",
    "TT-SMOKE-SUBSET": "run.py has no tabletop subset (training / evaluation ids, pairs branch, transfer range) matching "
                       "the smoke encoder's few ids; the smoke tabletop consumers would ask for the full pairs=1 inventory "
                       "(3600 ids) (Codex STAGE1V3-1c D)",
    "P2-ADDON": "calibrate-addon (TF+consistency) is refused under a physics-system mixture and at the smoke tier "
                "(run.py ctx_refused and its --updates 500 gate, unchanged at seg/P2-system-training c03d349); asked of P2",
    "E2-SEEDS": "the certification Monte Carlo seed and outer seed are registered by E2 (e2.constants MC_SEED, OUTER_SEED)",
    "P2-ACTCHK": "P2 (c03d349) checks a mixture job one generator at a time (tools/action_check.py run --job --dataset "
                 "<generator>), but the Stage 1 collapse rule reads one r_col per unit and run: the per-generator reports, "
                 "their combination and reference_predictors.py on a mixture (it takes one --system dataset) are not defined",
    "E2": "tools/exam_e2.py (exam measurement chain) is on branch seg/E2-exam-measurement-chain",
    "E3": "tools/physics_exam_v2/answer_sheet.py, judge_exam.py and the certification command are on branch seg/E3-system-judge",
    "TIERDW": "DINO-WM at the same tier (condition dino_wm_small) is on branch seg/TIERDW-dino-wm-tiers 4a508b9, not on the "
              "P2 line yet",
    "WMS": "planning evaluation (tools/make_wms_jobs.py) is on branch seg/WMS-c-on-V14, not merged",
}
DRAFT_PREFIX = "# PENDING"

STAGES = ("pin", "lc-ref", "encode", "calibrate", "lc", "lc-next", "encode-final", "reference", "exam-cert", "train", "collapse", "answer", "judge", "pack")

# ---------------------------------------------------------------- units (claim units) and scenes
SYSTEMS = ("kinematics", "newton", "collisions", "rotation", "vibration")     # textbook order of the five systems
CODES = dict(kinematics="K", newton="N", collisions="C", rotation="R", vibration="O", double_well="DW")
DW = "double_well"
UNITS = (*SYSTEMS, DW)
# Bootstrap stream of each system (prereg section 6, amendment 6 item 2): K 1, N 2, C 3, O 4, R 5. Recorded in the manifest.
BOOTSTRAP_K = dict(kinematics=1, newton=2, collisions=3, vibration=4, rotation=5)
# Scenes trained in a system but outside its headline mixture (PI card 3, 2026-12-17 12:06 UTC: pinball descriptive only).
DESCRIPTIVE_ONLY = {"collisions": ("bouncing_balls",)}
# v1.4 generators that are Stage 1 main-scene generators (dataset knob schedule=v14) rather than law-audit generators (spec=4)
V14_SCHEDULE = ("double_well", "pendulum", "bouncing_balls")
HELDOUT = ("prand=extrap", "prand=combo")       # layer-2 parameter conditions, test split only (prereg section 1.1)


def scene_key(row) -> str:
    """Learning-curve and P2 key of one textbook scene: the generator, or generator/scene for multi-scene generators."""
    return f"{row.generator}/{row.scene}" if row.scene else row.generator


def system_scenes(system) -> list:
    """Scene keys of one system in textbook order (first batch)."""
    rows = sorted((r for r in textbook.SCENES if r.system == system and r.first_batch), key=lambda r: r.scene_order)
    if not rows:
        raise SystemExit(f"textbook.SCENES has no first-batch scene of system {system}")
    return [scene_key(r) for r in rows]


def generators(unit) -> list:
    """Generators (encoded datasets) of one unit, in first-scene order, without repeats."""
    if unit == DW:
        return [DW]
    out = []
    for key in system_scenes(unit):
        g = key.split("/")[0]
        if g not in out:
            out.append(g)
    return out


def mixed(generator) -> bool:
    """A generator that serves several textbook scenes (P2 split table; encoded as a generator-order training prefix)."""
    return sum(k.split("/")[0] == generator for s in SYSTEMS for k in system_scenes(s)) > 1


def dataset_knobs(generator, mode="train") -> tuple:
    """(knobs, pending keys) of one generator's v1.4 Stage 1 dataset string; po_jepa.stage1_systems.dataset_of (P2) is the
    authority (encoder=vjepa21, horizon=64, prand, spec=4 or schedule=v14, tubelet=pair except the double well)."""
    from po_jepa import stage1_systems
    text = stage1_systems.dataset_of(generator, mode)
    name, _, count = text.rpartition(":")
    if count != "2000" or name.partition("~")[0] != generator:
        raise SystemExit(f"unexpected Stage 1 dataset string {text!r}")
    return name.partition("~")[2], ()


# ---------------------------------------------------------------- arms, seeds, tier, steps
class Arm:
    def __init__(self, name, condition, label, block, comparator, pending=(), addon=False):
        self.name, self.condition, self.label, self.block = name, condition, label, block
        self.comparator, self.pending, self.addon = comparator, tuple(pending), addon


ARMS = {a.name: a for a in (
    Arm("lf_full", "po_jepa_full", "LF-full (the method: --structure lf)", "required", False),
    Arm("tf", "matched_transformer", "TF (matched Transformer)", "required", True),
    Arm("jepa_wm", "jepa_wm_small", "JEPA-WM at the same tier", "wm", True),
    Arm("dino_wm", "dino_wm_small", "DINO-WM at the same tier", "wm", True, pending=("TIERDW",)),
    Arm("lf_no_consistency", "po_jepa_no_consistency", "LF-no-consistency (2x2)", "factorial", False),
    Arm("tf_consistency", "transformer_consistency", "TF+consistency (2x2)", "factorial", True, addon=True),
)}
BLOCKS = ("required", "wm", "factorial", "tabletop")
DEFAULT_BLOCKS = ("required", "wm", "tabletop")         # factorial = compute request Optional 1, added with --blocks
# Compute-contingency drop order (whole blocks on whole units; see the module docstring for which parts are self-chosen).
DROP_STEPS = (("drop_block", "tabletop"), ("reduce_seeds", "wm"), ("drop_block", "factorial"))
REDUCED_SEEDS = (1703,)
DROP_UNITS = ("kinematics", "newton", "vibration", "rotation", "collisions", DW)
NEVER_DROPPED = ("lf_full", "tf", "jepa_wm", "dino_wm")
NEVER_REDUCED = ("lf_full", "tf")

TIER = "3m"
UPDATES = 20000
SEEDS = (1703, 1704, 1705)
RESERVE_SEEDS = (1706, 1707)
COLLAPSE_THRESHOLD = 0.01
LC_SEEDS = (2703, 2704)
LC_FRACTIONS = (0.125, 0.25, 0.5, 1.0)
DEFAULT_COUNT = 1600            # training trajectories per scene before the learning curve; double well fixed (not in the curve)
CONTEXT = 32
METHOD = "lf"                   # msv.SCALE_METHOD["methods"]["lf"]: --structure lf (method frozen 2026-12-19, gain=4 LF 甲+)

# Tabletop formal block (Jerry 00:47 UTC, option 乙)
TT_SYSTEM = "tabletop"
TT_TRAIN = "encoder=vjepa21,pairs=1,tubelet=pair"
TT_FAMILIES = ("ood_pair", "ood_count", "ood_mass", "ood_friction")
TT_ARMS = ("lf_full", "tf")


def tt_family(family):
    return f"encoder=vjepa21,family={family},tubelet=pair"


# ---------------------------------------------------------------- profiles
class Profile:
    def __init__(self, name, updates, seeds, train_count, eval_ids, results, features, smoke):
        self.name, self.updates, self.seeds, self.train_count = name, updates, seeds, train_count
        self.eval_ids, self.results, self.features, self.smoke = eval_ids, results, features, smoke


PROFILES = dict(
    formal=Profile("formal", UPDATES, SEEDS, None, None, "../results-stage1v3", "../features-stage1v3", False),
    # Smoke: every kind of step once, at the smallest size that exercises it. Not a result; separate roots so nothing mixes.
    smoke=Profile("smoke", 500, SEEDS[:1], 16, 10, "../results-stage1v3-smoke", "../features-stage1v3-smoke", True),
)


# ---------------------------------------------------------------- table
class Table:
    def __init__(self, draft, threads=None):
        self.lines, self.blocked, self.draft, self.threads = [], {}, draft, threads

    def comment(self, text):
        self.lines.append(f"# {text}")

    def segment(self, name, text):
        self.lines.append(f"# ===== {name} {text} =====")

    def add(self, command, pending=()):
        if self.threads:
            command = f"PO_JEPA_THREADS={self.threads} {command}"
        pending = sorted(set(pending) & set(PENDING))
        if not pending:
            self.lines.append(command)
            return
        for key in pending:
            self.blocked[key] = self.blocked.get(key, 0)+1
        self.lines.append(f"{DRAFT_PREFIX}[{','.join(pending)}] {command}")

    def finish(self):
        if self.blocked and not self.draft:
            raise SystemExit("These lines wait for interfaces that are not merged; the formal table cannot be written yet "
                             "(add --draft to see it):\n" + "\n".join(f"- {k} ({n} lines): {PENDING[k]}"
                                                                     for k, n in sorted(self.blocked.items())))
        head = []
        if self.blocked:
            head = ["# DRAFT: lines starting with '# PENDING[...]' wait for these (run_jobs.py skips them as comments):"]
            head += [f"#   {k} ({n} lines): {PENDING[k]}" for k, n in sorted(self.blocked.items())]
        return head+self.lines


# ---------------------------------------------------------------- learning-curve decisions -> per-scene counts
def read_counts(directory, profile) -> dict:
    """{unit: {scene key: n}}. Reads <dir>/lc_decision_<system>.json (lc-decision/1: complete, final_counts) for
    every system; refuses an incomplete decision. Double well: fixed DEFAULT_COUNT. Smoke: profile.train_count everywhere."""
    if profile.smoke:
        return {u: {k: profile.train_count for k in (system_scenes(u) if u != DW else [DW])} for u in UNITS}
    if directory is None:
        raise SystemExit("--lc-decisions is required for this stage: per-scene training counts come from the learning curve")
    out = {DW: {DW: DEFAULT_COUNT}}
    for s in SYSTEMS:
        path = Path(directory)/f"lc_decision_{s}.json"
        if not path.is_file():
            raise SystemExit(f"{path} is missing: run the learning curve of {s} to completion first (stage lc / lc-next)")
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("complete") is not True:
            raise SystemExit(f"{path}: the learning curve of {s} is not complete (complete != true); run stage lc-next")
        counts = d.get("final_counts")
        keys = system_scenes(s)
        if type(counts) is not dict or set(counts) != set(keys):
            raise SystemExit(f"{path}: final_counts must name exactly the scenes {keys}")
        if any(type(v) is not int or v < 200 for v in counts.values()):
            raise SystemExit(f"{path}: every final count is an int of at least 200 (learning-curve floor)")
        out[s] = {k: counts[k] for k in keys}
    return out


def counts_flag(counts) -> str:
    return ",".join(f"{k}={n}" for k, n in counts.items())


# ---------------------------------------------------------------- execution manifest
def manifest_runs(blocks, units=UNITS, seeds=SEEDS) -> list:
    """(arm, unit, seed) of every confirmatory or descriptive training run in the chosen blocks, in a fixed order."""
    out = []
    for name, arm in ARMS.items():
        if arm.block in blocks:
            out += [(name, u, s) for u in units for s in seeds]
    if "tabletop" in blocks:
        out += [(name, TT_SYSTEM, s) for name in TT_ARMS for s in seeds]
    return out


def manifest(blocks, profile="formal") -> dict:
    """The execution manifest frozen at the protocol lock (prereg section 1.3): runs, drop order, reserve rule, data sizes."""
    return {
        "format": "stage1-v3-manifest/1", "profile": profile,
        "tier": TIER, "updates": PROFILES[profile].updates, "seeds": list(PROFILES[profile].seeds), "context_ticks": CONTEXT, "encoder": "vjepa21",
        "method_flags": msv.SCALE_METHOD["methods"][METHOD][0],
        "blocks": [b for b in BLOCKS if b in blocks],
        "units": {u: {"code": CODES[u], "scenes": (system_scenes(u) if u != DW else [DW]),
                      "descriptive_only_scenes": list(DESCRIPTIVE_ONLY.get(u, ())),
                      "bootstrap_k": BOOTSTRAP_K.get(u)} for u in UNITS},
        "arms": {n: {"condition": a.condition, "block": a.block, "comparator": a.comparator, "label": a.label}
                 for n, a in ARMS.items() if a.block in blocks},
        "tabletop": ({"system": TT_SYSTEM, "train": TT_TRAIN, "families": list(TT_FAMILIES), "arms": list(TT_ARMS),
                      "windows": "v7 (starts 0-20, T in {1,2,4,8}; TT8 branch rule); no 32-tick context",
                      "reporting": "descriptive only"} if "tabletop" in blocks else None),
        "runs": [list(r) for r in manifest_runs(blocks, seeds=PROFILES[profile].seeds)],
        "contingency": {"steps_in_order": [[k, b] for k, b in DROP_STEPS if b in blocks],
                        "reduced_seeds": list(REDUCED_SEEDS),
                        "units_in_order_within_a_step": list(DROP_UNITS), "never_dropped": list(NEVER_DROPPED),
                        "never_reduced": list(NEVER_REDUCED),
                        "dropped_runs": "stay in the manifest as missing (p = 1 placeholders); never deleted"},
        "replacement": {"arms": [n for n, a in ARMS.items() if a.comparator and a.block in blocks],
                        "seeds_in_order": list(RESERVE_SEEDS), "collapse_threshold": COLLAPSE_THRESHOLD,
                        "split": "validation"},
    }


def write_manifest(directory, blocks, profile="formal") -> str:
    d = Path(directory)
    path = d/"execution_manifest.json"
    text = json.dumps(manifest(blocks, profile), indent=1, sort_keys=True, ensure_ascii=False)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{path} exists and differs from this manifest: it is frozen at the protocol lock; change it "
                             "only by a dated amendment (new directory)")
    else:
        d.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (d/"execution_manifest.sha256").write_text(f"{digest}  execution_manifest.json\n", encoding="utf-8")
    return digest


def contingency_groups(m) -> list:
    """The compute-contingency cuts of a manifest, in their fixed order (amendment 8): each group is a list of
    (arm, unit, seed) cut together. A recorded contingency is always the first k groups, never a selection."""
    runs = [tuple(r) for r in m["runs"]]
    blocks = {ARMS[a].block for a, u, _ in runs if u != TT_SYSTEM} | ({"tabletop"} if any(u == TT_SYSTEM for _, u, _ in runs)
                                                                       else set())
    groups = []
    for kind, block in DROP_STEPS:
        if block not in blocks:
            continue
        if block == "tabletop":
            groups.append([r for r in runs if r[1] == TT_SYSTEM])
            continue
        runs_u = [r for r in runs if r[1] != TT_SYSTEM]
        for unit in DROP_UNITS:
            if kind == "reduce_seeds":
                g = [r for r in runs_u if ARMS[r[0]].block == block and r[1] == unit and r[2] not in REDUCED_SEEDS]
            else:
                g = [r for r in runs_u if ARMS[r[0]].block == block and r[1] == unit]
            if g:
                groups.append(g)
    return groups


def contingency_path(manifest_file) -> Path:
    return Path(manifest_file).parent/"contingency.json"


def read_contingency(manifest_file) -> frozenset:
    """Runs cut by the recorded compute contingency (<manifest dir>/contingency.json), validated against the manifest:
    the file names the manifest's sha256 and k, and lists exactly the first k groups. No file = nothing cut."""
    path = contingency_path(manifest_file)
    if not path.exists():
        return frozenset()
    body = json.loads(path.read_text(encoding="utf-8"))
    mbytes = Path(manifest_file).read_bytes()
    groups = contingency_groups(json.loads(mbytes))
    k = body.get("groups") if isinstance(body, dict) else None
    if not isinstance(body, dict) or body.get("format") != "stage1-v3-contingency/1" \
            or body.get("manifest_sha256") != hashlib.sha256(mbytes).hexdigest() or type(k) is not int \
            or not 0 <= k <= len(groups):
        raise SystemExit(f"{path}: not a contingency record of {manifest_file}")
    want = sorted(r for g in groups[:k] for r in g)
    if sorted(tuple(r) for r in body.get("dropped") or []) != want:
        raise SystemExit(f"{path}: 'dropped' is not exactly the first {k} contingency groups of the manifest")
    return frozenset(want)


def write_contingency(manifest_file, k) -> list:
    """Record that the first k contingency groups are cut (monotone: a later record may only cut more)."""
    groups = contingency_groups(json.loads(Path(manifest_file).read_bytes()))
    if not 0 <= k <= len(groups):
        raise SystemExit(f"--drop-groups is 0..{len(groups)}")
    path = contingency_path(manifest_file)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8")).get("groups")
        read_contingency(manifest_file)
        if k < old:
            raise SystemExit(f"{path} already cuts {old} groups: a cut is never undone")
    dropped = sorted(r for g in groups[:k] for r in g)
    path.write_text(json.dumps(dict(format="stage1-v3-contingency/1", groups=k, dropped=[list(r) for r in dropped],
                                    manifest_sha256=hashlib.sha256(Path(manifest_file).read_bytes()).hexdigest()),
                               indent=1), encoding="utf-8")
    return dropped


def check_manifest(manifest_file, blocks, profile) -> None:
    """Every stage reads the frozen execution manifest: the blocks and profile of this table must rebuild it byte for byte."""
    path = Path(manifest_file)
    if not path.is_file():
        raise SystemExit(f"{path} is missing: write the execution manifest first (stage pin)")
    text = json.dumps(manifest(blocks, profile), indent=1, sort_keys=True, ensure_ascii=False)
    if path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} differs from the manifest of --blocks {','.join(blocks)} --profile {profile}: this table "
                         "is not the frozen run set")


def expected(blocks, seeds) -> dict:
    """{unit: {arm: [seeds]}} the exam judgement expects (missing answers are placeholders, families never shrink)."""
    out = {}
    for name, unit, seed in manifest_runs(blocks, seeds=seeds):
        if unit != TT_SYSTEM:
            out.setdefault(unit, {}).setdefault(name, []).append(seed)
    return out


# ---------------------------------------------------------------- paths and flags
# Space-consistency structure of the formal root: "off" (squared spatial term), the configuration the 2026-12-19 gain=4 LF
# freeze verdict (甲＋) was measured on. Jerry 2026-12-20 01:27 UTC (reversing his 01:22 choice of inv-nyq): inv-nyq is an
# ablation, measured first by the machine-B LF ladder run (1m, gain=4 double well, seed 1703, with its action check).
SPACE_STRUCTURE = "off"


def root_tag() -> str:
    return f"s{TIER}-{METHOD}" + ("" if SPACE_STRUCTURE == "off" else f"-s{SPACE_STRUCTURE.replace('-', '')}")


def root_flags() -> str:
    """Scale-ladder flags + the method structure + every other method flag pinned to its default (no environment reliance)."""
    flag = msv.SCALE_METHOD["methods"][METHOD][0]+(f" --space-structure {SPACE_STRUCTURE}" if SPACE_STRUCTURE != "off" else "")
    chosen = {t for t in flag.split() if t.startswith("--")}
    pins = " ".join(f"{n} {v}" for n, v in msv.METHOD_DEFAULT_FLAGS if n not in chosen)
    return " ".join(x for x in (msv.scale_flags(TIER), flag, pins) if x)


def results_root(p):
    return f"{p.results}/{root_tag()}"


def run_dir(p, arm, unit, seed):
    return f"{results_root(p)}/{unit}/seed{seed}/{ARMS[arm].condition}"


def table_train_count(generator) -> int:
    """Training ids per scene of a mixed generator in the P2 split table (configs/splits/multi_scene_ids.json)."""
    from po_jepa import datasets
    return min(len(r["train"]) for r in datasets.scene_table()[generator].values())


def mix_ext(counts) -> tuple:
    """("P2-MIX-EXT",) when a scene of a mixed generator asks for more training ids than the P2 split table lists."""
    return ("P2-MIX-EXT",) if any(mixed(k.split("/")[0]) and n > table_train_count(k.split("/")[0])
                                  for k, n in (counts or {}).items()) else ()


def prefix_length(generator, counts) -> int:
    """Codex STAGE1V3-fix3 P2-2: the ONE resolver of the encoded training prefix N of a mixed generator, shared with
    lc_generate_encode (learning_curve_io.encode_train_count) and encode_v7: po_jepa.datasets.train_prefix_length over the split
    table. The encoded inventory is textbook.train_ids(N) (a superset); consumers take the first n_s of each scene list."""
    from po_jepa import datasets
    return datasets.train_prefix_length(generator, {k: n for k, n in counts.items() if k.split("/")[0] == generator})


def unit_data(unit, counts, p) -> tuple:
    """(dataset flags of run.py for one unit, pending keys)."""
    smoke = f" --smoke-eval-count {p.eval_ids}" if p.smoke else ""
    if unit == DW:
        knobs, pend = dataset_knobs(DW)
        flags = f"--system {DW} --variant {knobs} --trajectories 2000 --scene-context {CONTEXT}"
        if p.smoke:
            flags += f" --scene-train-counts {DW}={p.train_count}"
        return flags+smoke, pend
    flags = f"--physics-system {unit} --scene-train-counts {counts_flag(counts[unit])} --scene-context {CONTEXT}"
    return flags+smoke, mix_ext(counts[unit])


def feats(p):
    return f"{p.features}/vjepa21"


def unit_feats(unit, p):
    """--features-root of a unit's run.py lines: the parent folder for a physics-system mixture (run.py appends each
    generator's dataset folder), the dataset folder itself for the double well (no mixture: read as given)."""
    if unit == DW:
        return f"{feats(p)}/{DW}~{dataset_knobs(DW)[0]}-2000"
    return feats(p)


def tt_feats(p, knobs):
    return f"{p.features}/tabletop/{TT_SYSTEM}~{knobs}-2000"


def enc_flags(a):
    return f"--upstream-root {a.upstream_root} --checkpoint {a.encoder}"


# ---------------------------------------------------------------- stages
def stage_pin(t, a, p):
    t.segment("S1V3-P0", "one code version for all of Stage 1 (CPU, FIRST line of every later stage): sha256 of every "
              "result-relevant source file (src/po_jepa, configs, run.py) under <dir>/sources.json; later calls fail on any "
              "difference (Stage 1 prereg v1.2 note seven, item 30)")
    t.add(f"python tools/make_stage1_v3_jobs.py --pin-sources {p.results}/code-pin")
    t.segment("S1V3-P1", "execution manifest (CPU; before any training; frozen at the protocol lock)")
    t.add(f"python tools/make_stage1_v3_jobs.py --write-manifest {p.results}/manifest --blocks {','.join(a.blocks)}"
          + (" --profile smoke" if p.smoke else ""))


def encode_lines(t, a, p, unit, counts=None, splits="train,validation,test", final=False):
    """encode + finalize commands of the generators of one unit (counts: per-scene training counts; None = registry 1600)."""
    out_enc, out_fin = [], []
    for g in generators(unit):
        knobs, pend = dataset_knobs(g)
        keys = [k for k in (counts or {}) if k.split("/")[0] == g]
        extra = ""
        if p.smoke:
            # P2 smoke tier: the first p.eval_ids validation / test ids (of every scene for a mixed generator)
            n = prefix_length(g, {k: p.train_count for k in keys}) if mixed(g) and keys else p.train_count
            extra = f" --train-count {n} --eval-count {p.eval_ids}"
        elif mixed(g) and keys:
            # Codex STAGE1V3-1c B / fix3 P2-2: N = the generator-order prefix holding the first final_counts[scene] ids of
            # every scene (one resolver, shared with lc_generate_encode); finalize records that prefix and the per-scene
            # validation / test lists of the split table, never the registry 2000
            pend = (*pend, *mix_ext({k: counts[k] for k in keys}))
            if not mix_ext({k: counts[k] for k in keys}):
                extra = f" --train-count {prefix_length(g, counts)}"
        elif keys and max(counts[k] for k in keys) > DEFAULT_COUNT:
            # one-scene generator above 1600: textbook.train_ids(n), the extension ids after 1599 (P2 encode_v7)
            extra = f" --train-count {max(counts[k] for k in keys)}"
        name = f"{g}~{knobs}"
        out = f"{feats(p)}/{name}-2000"
        for i in range(a.shards):
            out_enc.append((f"python tools/encode_v7.py encode --system {g} --variant {knobs} --trajectories 2000 --splits {splits}"
                            f"{extra} {enc_flags(a)} --output {out} --device cuda:0 --shard {i}/{a.shards}", pend))
        out_fin.append((f"python tools/encode_v7.py finalize --system {g} --variant {knobs} --trajectories 2000 --splits {splits}"
                        f"{extra} --output {out}", pend))
    return out_enc, out_fin


def stage_encode(t, a, p, counts=None, final=False):
    if not final:
        t.comment("This stage encodes the double-well unit (not in the learning curve), the layer-2 held-out test sets, the "
                  "tabletop block and, last, the five systems' training and validation caches with the learning-curve tool "
                  "(base counts) plus their frame-hash check; stage calibrate reads those caches.")
    enc, fin = [], []
    if final:
        for u in SYSTEMS:
            e, f = encode_lines(t, a, p, u, counts[u] if counts else None, final=True)
            enc += e
            fin += f
    else:
        e, f = encode_lines(t, a, p, DW)
        enc += e
        fin += f
        for u in UNITS:
            for g in generators(u):
                for h in HELDOUT:
                    knobs, pend = dataset_knobs(g, h.split("=")[1])
                    extra = f" --eval-count {p.eval_ids}" if p.smoke else ""
                    out = f"{feats(p)}/{g}~{knobs}-2000"
                    enc += [(f"python tools/encode_v7.py encode --system {g} --variant {knobs} --trajectories 2000 --splits test"
                             f"{extra} {enc_flags(a)} --output {out} --device cuda:0 --shard {i}/{a.shards}", pend)
                            for i in range(a.shards)]
                    fin.append((f"python tools/encode_v7.py finalize --system {g} --variant {knobs} --trajectories 2000 "
                                f"--splits test{extra} --output {out}", pend))
        if "tabletop" in a.blocks:
            sets = [(TT_TRAIN, "train,validation,test")] + [(tt_family(f), "test") for f in TT_FAMILIES]
            for knobs, splits in sets:
                extra = f" --train-count {p.train_count} --eval-count {p.eval_ids}" if p.smoke else ""
                # the smoke tabletop encoder subset waits with its consumers (run.py has no matching tabletop subset)
                pend = ("TT-SMOKE-SUBSET",) if p.smoke else ()
                out = tt_feats(p, knobs)
                enc += [(f"python tools/encode_v7.py encode --system {TT_SYSTEM} --variant {knobs} --trajectories 2000 "
                         f"--splits {splits}{extra} {enc_flags(a)} --output {out} --device cuda:0 --shard {i}/{a.shards}", pend)
                        for i in range(a.shards)]
                fin.append((f"python tools/encode_v7.py finalize --system {TT_SYSTEM} --variant {knobs} --trajectories 2000 "
                            f"--splits {splits}{extra} --output {out}", pend))
    t.segment("S1V3-ENC" + ("F" if final else ""), f"encode (GPU, {len(enc)} independent commands; V-JEPA 2.1 loads at about "
              "8.1 GB host memory per process)")
    for cmd, pend in enc:
        t.add(cmd, pend)
    t.segment("S1V3-ENCZ" + ("F" if final else ""), f"finalize (CPU, {len(fin)} commands, after the encode segment)")
    for cmd, pend in fin:
        t.add(cmd, pend)
    if not final:
        # the five systems' training caches come from the learning-curve tool; the calibration (next stage) reads them
        stage_lc_encode(t, a, p)


def lc_layout(p):
    return " --layout configs/learning_curve/lc_smoke_layout.json" if p.smoke else ""


def lc_root(p, system):
    return f"{p.results}/learning-curve/{system}"


def calib_data(unit, p) -> tuple:
    """run.py dataset flags of the unit's calibration. The calibration file is keyed by the mixture tag mix-<system>
    (P2: one per system and root, shared by every training count), so it is written once, after the base encode and
    BEFORE the learning curve, with P2's default counts; every later run of the root (curve, formal, reserve) reads it."""
    smoke = f" --smoke-eval-count {p.eval_ids}" if p.smoke else ""
    if unit == DW:
        return unit_data(DW, None, p)
    n = p.train_count if p.smoke else DEFAULT_COUNT
    # Codex STAGE1V3-1c A, option 1 (P2 c03d349): a system with a mixed generator names its calibration ids (every scene key
    # = 1600 = the whole per-scene training lists of the split table, the P2 default id set), so the calibration reads the
    # extended learning-curve cache through the subset path and records scene_train_counts and train_ids_sha256
    explicit = p.smoke or any(mixed(g) for g in generators(unit))
    counts = f" --scene-train-counts {counts_flag({k: n for k in system_scenes(unit)})}" if explicit else ""
    return f"--physics-system {unit}{counts} --scene-context {CONTEXT}{smoke}", ()


def stage_calibrate(t, a, p, runs):
    units = [u for u in UNITS if any(x == u for _, x, _ in runs)]
    t.segment("S1V3-C", f"calibration (GPU, {len(units)} units: sigma_z and lambda_s of the method root on the unit's "
              "mixture, written to configs/calibration/ and pinned by sha256 in the code pin; every arm of the root and "
              "every learning-curve run reads it). Run after stage encode and BEFORE stage lc")
    for u in units:
        data, pend = calib_data(u, p)
        t.add(f"python run.py calibrate {data} --updates {p.updates} {root_flags()} --features-root {unit_feats(u, p)} "
              f"--device cuda:0 --output {results_root(p)}/calibrate/{u}", pend)


def lc_smoke(p):
    """LC2 (cf2499c): the smoke layout (lc_layout) carries smoke_eval_count and lc_train_eval passes it to run.py itself;
    lc_train_eval has no --smoke-eval-count flag, so nothing is added here."""
    return ""


def lc_run_flags(p):
    """Codex STAGE1V3-fix4 P2-1: arm / scale / updates of a learning-curve run are the layout's run_config, which
    lc_train_eval uses when none is given and checks when one is. The smoke layout fixes lf_full / 1m / 500, so smoke lines
    pass none of them; formal lines pin lf_full / TIER / UPDATES (a test compares them with lc_prerun_layout.json)."""
    return "" if p.smoke else f" --arm lf_full --scale {TIER} --updates {p.updates}"


def lc_layout_file(p):
    return ROOT/"configs"/"learning_curve"/("lc_smoke_layout.json" if p.smoke else "lc_prerun_layout.json")


LC_NEXT_ROLES = ("add", "confirm")   # lc_train_eval --role (lc_decide's next_runs); curve runs come from stage lc


def lc_next_out(role, seed, counts, base) -> str:
    """Codex STAGE1V3-fix4 P2-3: one output directory per decided run. Role, the raised scene and its count of an add run
    (readable) and a digest of the full counts (stable across rounds, so a later 3200 -> 6400 run gets a new directory)."""
    digest = hashlib.sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest()[:10]
    raised = "".join(f"-{k.replace('/', '.')}-{n}" for k, n in counts.items() if role == "add" and n != base)
    return f"{role}{raised}-c{digest}-s{seed}"


def lc_reference(p):
    return f"{p.results}/lc-reference/lc_reference_hashes.json"


def stage_lc_ref(t, a, p):
    t.comment("Run on the LOCAL machine (CPU, no encoder weights), before anything is sent to the rented machine; upload "
              "the reference file with the task package. The rented machine regenerates the trajectories and stage lc checks "
              "their frame hashes against this file before any training (LC2 task sheet section 6, step 3).")
    t.segment("S1V3-LCREF", f"generate the first training ids of every system (CPU, {len(SYSTEMS)} independent)")
    tmp = f"{p.results}/lc-reference/features"
    for s in SYSTEMS:
        t.add(f"python tools/lc_generate_encode.py --system {s} --features-root {tmp} --max-count 5 --splits train "
              f"--fake-encoder --device cpu{lc_layout(p)}")
    # Codex STAGE1V3-1c C: one segment per merge (run_jobs.py runs a segment only after the previous one finished); no
    # shell operators, which the runner's shlex.split / shlex.join would quote into plain arguments
    for i, s in enumerate(SYSTEMS, 1):
        t.segment(f"S1V3-LCREF2-{i}", f"merge the frame hashes of {s} into the ONE reference file (CPU, 1 command; every "
                  "call rewrites the file, so the merges run one segment after another)")
        t.add(f"python tools/lc_check_hashes.py make-reference --system {s} --features-root {tmp} "
              f"--out {lc_reference(p)}{lc_layout(p)}")


def stage_lc_encode(t, a, p):
    t.segment("S1V3-LCE", f"encode the training and validation splits for the learning curve (GPU, {len(SYSTEMS)} commands)")
    for s in SYSTEMS:
        size = " --max-count 16" if p.smoke else " --max-count 1600"
        t.add(f"python tools/lc_generate_encode.py --system {s} --features-root {feats(p)}{size} --splits train,validation "
              f"{enc_flags(a)} --device cuda:0{lc_layout(p)}")
    t.segment("S1V3-LCH", "check the encoded learning-curve ids against the reference hashes (CPU)")
    for s in SYSTEMS:
        t.add(f"python tools/lc_check_hashes.py check --features-root {feats(p)} --system {s} "
              f"--reference {lc_reference(p)}{lc_layout(p)}")


def stage_lc(t, a, p):
    t.comment("Learning curve (four-systems prereg section 1.2; task sheet task-sheets/2026-12-17_learning-curve-prerun/): "
              "LF-full only, seeds 2703 (all fractions) and 2704 (100%), validation metrics only; runs and checkpoints are "
              "exploratory and never enter a confirmatory result. Double well and tabletop are not in the learning curve.")
    runs = [(f, 2703) for f in LC_FRACTIONS] + [(1.0, 2704)]
    t.segment("S1V3-LCR", f"learning-curve runs, round 1 (GPU, {len(runs)*len(SYSTEMS)} independent)")
    for s in SYSTEMS:
        for frac, seed in runs:
            t.add(f"python tools/lc_train_eval.py --system {s} --features-root {feats(p)} --train-fraction {frac} --seed {seed}"
                  f"{lc_run_flags(p)} --eval-split validation --device cuda:0{lc_layout(p)}"
                  f"{lc_smoke(p)} --out {lc_root(p, s)}/r1-f{frac}-s{seed}")
    stage_lc_decide(t, p)


def stage_lc_decide(t, p):
    t.segment("S1V3-LCD", "decide per-scene counts (CPU). Exit 0 = complete; exit 3 = more runs needed: run stage lc-next "
              "with the same --lc-decisions directory, then this segment again; exit 2 = invalid input (stop)")
    for s in SYSTEMS:
        t.add(f"python tools/lc_decide.py --system {s} --runs {lc_root(p, s)} --out {p.results}/lc-decisions/"
              f"lc_decision_{s}.json{lc_layout(p)}")
        t.add(f"python tools/lc_plot.py --system {s} --runs {lc_root(p, s)} --out {p.results}/lc-decisions/curves_{s}.png{lc_layout(p)}")


def stage_lc_next(t, a, p):
    if a.lc_decisions is None:
        raise SystemExit("--lc-decisions is required for stage lc-next")
    from po_jepa import learning_curve as lcm
    layout = lcm.load_layout(lc_layout_file(p))
    lines = []
    for s in SYSTEMS:
        path = Path(a.lc_decisions)/f"lc_decision_{s}.json"
        if not path.is_file():
            raise SystemExit(f"{path} is missing: run stage lc first")
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("complete") is True:
            continue
        for i, r in enumerate(d.get("next_runs") or []):
            counts, role, seed = r.get("scene_train_counts"), r.get("role"), r.get("seed")
            if type(counts) is not dict or set(counts) != set(system_scenes(s)):
                raise SystemExit(f"{path}: next_runs[{i}].scene_train_counts must name exactly {system_scenes(s)}")
            # Codex STAGE1V3-fix4 P2-2: lc_train_eval needs --role add|confirm with explicit counts; check the run with
            # LC2's own run rules so a bad decision stops here, not on the rented machine
            if role not in LC_NEXT_ROLES:
                raise SystemExit(f"{path}: next_runs[{i}].role must be one of {LC_NEXT_ROLES}, got {role!r}")
            try:
                lcm.validate_run_spec(s, seed, role, counts, layout, f"{path}: next_runs[{i}]")
            except ValueError as exc:
                raise SystemExit(str(exc))
            lines.append((s, role, seed, counts))
    outs = [f"{lc_root(p, s)}/{lc_next_out(role, seed, c, layout.base_train)}" for s, role, seed, c in lines]
    if len(set(outs)) != len(outs):
        raise SystemExit(f"{a.lc_decisions}: two next_runs name the same run (same system, role, seed and counts)")
    if not lines:
        t.comment("Every learning curve is complete: nothing to run. Go on with stage encode-final.")
        return
    t.segment("S1V3-LCX", f"encode extension ids the next runs need (GPU, {len({s for s, *_ in lines})} commands)")
    for s in sorted({s for s, *_ in lines}, key=SYSTEMS.index):
        need = {}
        for x, _, _, c in lines:
            if x == s:
                for k, n in c.items():
                    need[k] = max(need.get(k, 0), n)
        t.add(f"python tools/lc_generate_encode.py --system {s} --features-root {feats(p)} --counts {counts_flag(need)} "
              f"--splits train,validation {enc_flags(a)} --device cuda:0{lc_layout(p)}", mix_ext(need))
    t.segment("S1V3-LCN", f"learning-curve runs named by the decisions (GPU, {len(lines)} independent)")
    for (s, role, seed, c), out in zip(lines, outs):
        t.add(f"python tools/lc_train_eval.py --system {s} --features-root {feats(p)} --scene-train-counts {counts_flag(c)} "
              f"--role {role} --seed {seed}{lc_run_flags(p)} --eval-split validation --device cuda:0"
              f"{lc_layout(p)}{lc_smoke(p)} --out {out}", mix_ext(c))
    stage_lc_decide(t, p)


def manifest_path(p):
    return f"{p.results}/manifest/execution_manifest.json"


def refs_root(p):
    return f"{p.results}/action-check-reference"


def stage_reference(t, a, p, counts):
    t.comment("Before any training result is looked at (Stage 1 prereg section 7, note of 15:35 UTC): per unit, the reference "
              "predictors' relative_shift:swap on the same validation windows the collapse check uses. No Stage 1 model is "
              "read. Return the reference directory ahead of any training result.")
    t.segment("S1V3-RF", f"reference predictors: fit on the training split (CPU, {len(UNITS)} commands)")
    for u in UNITS:
        data, pend = unit_data(u, counts, p)
        t.add(f"python tools/reference_predictors.py fit {data} --features {feats(p)} --output {refs_root(p)}/fit/{u}",
              (*pend, "P2-ACTCHK"))
    t.segment("S1V3-RA", f"reference predictors through the action check, validation split (GPU, {len(UNITS)} commands)")
    for u in UNITS:
        data, pend = unit_data(u, counts, p)
        t.add(f"python tools/reference_predictors.py action-check --fit {refs_root(p)}/fit/{u} {data} --features {feats(p)} "
              f"--split validation --output-dir {refs_root(p)}/{u}-validation --device cuda:0", (*pend, "P2-ACTCHK"))


def e2_root(p):
    return f"{p.results}/exam/e2"


def certification_seeds() -> tuple:
    """(MC seed, outer seed, pending keys): registered by E2 next to its other seeds (physics_exam_v2.e2.constants
    MC_SEED, OUTER_SEED); until then the certification lines are PENDING[E2-SEEDS]."""
    try:
        from po_jepa.physics_exam_v2.e2 import constants as e2c
        return int(e2c.MC_SEED), int(e2c.OUTER_SEED), ()
    except (ImportError, AttributeError):
        return "<E2.MC_SEED>", "<E2.OUTER_SEED>", ("E2-SEEDS",)


def stage_exam_cert(t, a, p):
    mc, outer, seed_pend = certification_seeds()
    smoke = " --smoke" if p.smoke else ""
    t.comment("Exam measurement chain E2 and certification (four-systems prereg sections 1.4, 3, 5): everything here is done "
              "before any model answer sheet is opened. Steps 1-4 may run in parallel with training once the caches exist.")
    units = UNITS
    t.segment("S1V3-X1", f"intervention bank (CPU, {len(units)} commands)")
    for u in units:
        t.add(f"python tools/exam_e2.py bank --system {u} --out {e2_root(p)}/{u}/bank{smoke}", ("E2",))
    t.segment("S1V3-X2", f"window manifests (CPU, {len(units)*3} commands)")
    for u in units:
        for split in ("validation", "certification", "test"):
            t.add(f"python tools/exam_e2.py windows --system {u} --split {split} --bank {e2_root(p)}/{u}/bank "
                  f"--out {e2_root(p)}/{u}/windows/{split}{smoke}", ("E2",))
    t.segment("S1V3-X3", f"readers and observation model (CPU or GPU, {len(units)*2} commands)")
    for u in units:
        t.add(f"python tools/exam_e2.py readers --system {u} --features-root {feats(p)} --out {e2_root(p)}/{u}/readers{smoke}",
              ("E2",))
        t.add(f"python tools/exam_e2.py obsmodel --system {u} --features-root {feats(p)} --out {e2_root(p)}/{u}/obsmodel{smoke}",
              ("E2",))
    t.segment("S1V3-X5", f"references, shortcuts and known-form fits (CPU, {len(units)*2*a.shards} commands)")
    for u in units:
        for split in ("certification", "test"):
            for i in range(a.shards):
                t.add(f"python tools/exam_e2.py references --system {u} --split {split} --out {e2_root(p)}/{u}/refs "
                      f"--shard {i}/{a.shards}{smoke}", ("E2",))
    t.segment("S1V3-X6", f"encode reference and u' frames (GPU, {len(units)} commands)")
    for u in units:
        t.add(f"python tools/exam_e2.py encode-refs --system {u} --refs {e2_root(p)}/{u}/refs --encoder vjepa21 "
              f"--checkpoint {a.encoder} --upstream-root {a.upstream_root} --device cuda:0{smoke}", ("E2",))
    t.segment("S1V3-X7", f"certification slot inputs (CPU, {len(units)} commands)")
    for u in units:
        t.add(f"python tools/exam_e2.py slots --system {u} --split certification --out {e2_root(p)}/{u}/slots{smoke}", ("E2",))
    t.segment("S1V3-X8", f"certification and tier selection, frozen record (CPU, {len(units)} commands)")
    for u in units:
        t.add(f"python tools/physics_exam_v2/certify_exam.py --e2 {e2_root(p)}/{u} --system {u} --mc-seed {mc} "
              f"--outer-seed {outer} --out {p.results}/exam/certification/{u}/record.json" + (" --dev" if p.smoke else ""),
              ("E3", *seed_pend))


def stage_train(t, a, p, counts, runs):
    flags = root_flags()
    upd = f"--updates {p.updates}"
    root = results_root(p)
    tt = [(n, u, s) for n, u, s in runs if u == TT_SYSTEM]
    main = [(n, u, s) for n, u, s in runs if u != TT_SYSTEM]
    units = [u for u in UNITS if any(x == u for _, x, _ in main)]
    if a.reserve is None:
        t.segment("S1V3-T0", "exam expectation list (CPU, before any training): <results>/exam/expected.json")
        t.add(f"python tools/make_stage1_v3_jobs.py --write-expected {p.results}/exam --blocks {','.join(a.blocks)}"
              + (" --profile smoke" if p.smoke else ""))
        t.segment("S1V3-C2", f"check (GPU, {len(units)} commands, one per unit)")
        for u in units:
            data, pend = unit_data(u, counts, p)
            t.add(f"python run.py check {data} {upd} {flags} --features-root {unit_feats(u, p)} --device cuda:0 "
                  f"--output {root}/check-{u}", pend)
        if any(ARMS[n].addon for n, _, _ in main):
            t.segment("S1V3-CA", "add-on calibration of TF+consistency (GPU, one per unit; after S1V3-C)")
            for u in units:
                data, pend = unit_data(u, counts, p)
                t.add(f"python run.py calibrate-addon {data} {upd} {flags} --base-calibration local --features-root "
                      f"{unit_feats(u, p)} --device cuda:0 --output {root}/calibrate-addon/{u}", (*pend, "P2-ADDON"))
        if any(ARMS[n].block == "wm" for n, _, _ in main):
            t.comment("JEPA-WM (jepa_wm_small) and DINO-WM (dino_wm_small) at the same tier: same line as LF-full and TF with "
                      "only the condition changed; they read the root's calibration and need no add-on calibration.")
    if a.reserve is not None:
        t.segment("S1V3-RG", "replacement gate (CPU, FIRST): each listed run is the collapse plan's next replacement; exit 1 = "
                  "run nothing below")
        t.add(f"python tools/collapse_stage1_v3.py --results {results_root(p)} --manifest {manifest_path(p)} --references "
              f"{refs_root(p)} --require-reserve {a.reserve}")
    dropped = read_contingency(manifest_path(p)) if Path(manifest_path(p)).is_file() else frozenset()
    if any(r in dropped for r in main):
        t.comment(f"{sum(r in dropped for r in main)} manifest runs are cut by the recorded compute contingency "
                  "(manifest/contingency.json): not trained, kept as missing placeholders.")
        main = [r for r in main if r not in dropped]
    tt = [r for r in tt if r not in dropped]
    t.segment("S1V3-D", f"training + evaluation (GPU, {len(main)} trainings" + ("" if a.reserve else
              f" and {len(units)} identity evaluations") + "; three runs share one GPU)")
    for n, u, s in main:
        data, pend = unit_data(u, counts, p)
        t.add(f"python run.py run {data} {upd} --seed {s} --condition {ARMS[n].condition} {flags} --features-root {unit_feats(u, p)} "
              f"--device cuda:0 --output {run_dir(p, n, u, s)}",
              (*pend, *ARMS[n].pending, *(("P2-ADDON",) if ARMS[n].addon else ())))
    if a.reserve is None:
        for u in units:
            data, pend = unit_data(u, counts, p)
            t.add(f"python run.py run {data} {upd} --seed {p.seeds[0]} --condition identity {flags} --features-root {unit_feats(u, p)} "
                  f"--device cuda:0 --output {root}/{u}/seed{p.seeds[0]}/identity", pend)
    if tt:
        stage_train_tabletop(t, a, p, tt)


def stage_train_tabletop(t, a, p, runs):
    flags = root_flags()
    root = f"{p.results}/tabletop-{root_tag()}"
    n = 2000
    upd = f"--updates {p.updates}"
    data = f"--system {TT_SYSTEM} --variant {TT_TRAIN} --trajectories {n}"
    smoke = ""      # --smoke-eval-count is for registered v1.4 datasets only; the tabletop smoke encodes few ids instead
    # Codex STAGE1V3-1c D: the pairs=1 spec stays 3600 ids at any update count; until run.py takes a tabletop subset that
    # matches the smoke encoder's, every smoke tabletop consumer waits (the formal block reads the full inventory)
    pend = ("TT-SMOKE-SUBSET",) if p.smoke else ()
    fr = tt_feats(p, TT_TRAIN)
    t.comment("Tabletop formal block (Jerry 00:47 UTC, option 乙): v7 windows (no --scene-context), descriptive only.")
    if a.reserve is None:
        t.segment("S1V3-TTC", "tabletop calibration (GPU, 1 command)")
        t.add(f"python run.py calibrate {data}{smoke} {upd} {flags} --features-root {fr} --device cuda:0 "
              f"--output {root}/calibrate/{TT_SYSTEM}~{TT_TRAIN}", pend)
        t.segment("S1V3-TTC2", "tabletop check (GPU, 1 command, after the calibration)")
        t.add(f"python run.py check {data}{smoke} {upd} {flags} --features-root {fr} --device cuda:0 "
              f"--output {root}/check-{TT_SYSTEM}", pend)
    t.segment("S1V3-TTD", f"tabletop training + evaluation (GPU, {len(runs)} trainings" + ("" if a.reserve else " and 1 identity")
              + ")")
    for name, _, s in runs:
        t.add(f"python run.py run {data}{smoke} {upd} --seed {s} --condition {ARMS[name].condition} {flags} --features-root {fr} "
              f"--device cuda:0 --output {root}/{TT_SYSTEM}~{TT_TRAIN}/seed{s}/{ARMS[name].condition}", pend)
    conds = [(ARMS[x].condition, s) for x, _, s in runs]
    if a.reserve is None:
        t.add(f"python run.py run {data}{smoke} {upd} --seed {p.seeds[0]} --condition identity {flags} --features-root {fr} "
              f"--device cuda:0 --output {root}/{TT_SYSTEM}~{TT_TRAIN}/seed{p.seeds[0]}/identity", pend)
        conds.append(("identity", p.seeds[0]))
    t.segment("S1V3-TTH", f"tabletop held-out family transfer (GPU, {len(conds)*len(TT_FAMILIES)} independent; 16x16 window)")
    for fam in TT_FAMILIES:
        ff = tt_feats(p, tt_family(fam))
        for cond, s in conds:
            src = "" if cond == "identity" else f" --training-run {root}/{TT_SYSTEM}~{TT_TRAIN}/seed{s}/{cond}"
            t.add(f"python run.py transfer {data}{smoke} {upd} --seed {s} --condition {cond} --test-variant pairs=0,family={fam}"
                  f"{src} {flags} --features-root {ff} --device cuda:0 "
                  f"--output {root}/transfer/{TT_SYSTEM}~{tt_family(fam)}/seed{s}/{cond}", pend)
    t.segment("S1V3-TTE", "tabletop summary (CPU)")
    t.add(f"python tools/summarize_v7.py --results {root} --output {root}/summary-stage1v3", pend)


def stage_collapse(t, a, p, counts, runs):
    main = [(n, u, s) for n, u, s in runs if u != TT_SYSTEM]
    cut = read_contingency(manifest_path(p)) if Path(manifest_path(p)).is_file() else frozenset()
    main = [r for r in main if r not in cut]          # cut runs: missing placeholders, nothing to check or answer
    t.comment(f"Action-path collapse check (Stage 1 prereg v1.1 section 8.2; four-systems prereg section 8): validation split "
              f"only, every run, ours included; r_col < {COLLAPSE_THRESHOLD:g} = collapsed. Decided and recorded before any "
              "test answer sheet. Replacement seeds only for comparator arms, in the order "
              f"{', '.join(map(str, RESERVE_SEEDS))}; the table prints the --reserve list for this generator.")
    t.segment("S1V3-AG", "reference gate (CPU, FIRST): every unit's reference table is there and clear. Exit 1 = STOP: run "
              "nothing below and read no run's r_col; hand the reference table to the prereg thread")
    t.add(f"python tools/collapse_stage1_v3.py --manifest {manifest_path(p)} --references {refs_root(p)} --require-clear")
    t.segment("S1V3-AC", f"action check of every run (GPU, {len(main)} independent)")
    for n, u, s in main:
        # Codex STAGE1V3-1c E: the wrapper resolves the attempt with the collapse table's own rule (newest -resumeN) at run
        # time and calls tools/action_check.py run --job <that attempt> with the arguments after '--'
        t.add(f"python tools/collapse_stage1_v3.py --action-check {run_dir(p, n, u, s)} --arm {n} -- --split validation "
              f"--output {results_root(p)}/action-check/{u}/seed{s}/{ARMS[n].condition}.json --device cuda:0", ("P2-ACTCHK",))
    t.segment("S1V3-AS", "collapse table and replacement list (CPU): r_col.json, diverged.json, stopped_early.json")
    t.add(f"python tools/collapse_stage1_v3.py --results {results_root(p)} --manifest {manifest_path(p)} "
          f"--references {refs_root(p)} --output {p.results}/collapse")


def stage_answer(t, a, p, counts, runs):
    main = [(n, u, s) for n, u, s in runs if u != TT_SYSTEM]
    cut = read_contingency(manifest_path(p)) if Path(manifest_path(p)).is_file() else frozenset()
    main = [r for r in main if r not in cut]          # cut runs: missing placeholders, nothing to check or answer
    dev = " --dev" if p.smoke else ""
    t.segment("S1V3-XG", "gate (CPU, FIRST): every run in the manifest has its collapse mark; exit 1 = produce no answer sheet")
    t.add(f"python tools/collapse_stage1_v3.py --results {results_root(p)} --manifest {manifest_path(p)} "
          f"--references {refs_root(p)} --require-complete")
    t.segment("S1V3-X", f"answer sheets (GPU, {len(main)} independent; u and u' together, every registered window)")
    for n, u, s in main:
        t.add(f"python tools/physics_exam_v2/answer_sheet.py --run {run_dir(p, n, u, s)} --features-root {unit_feats(u, p)} "
              f"--e2 {e2_root(p)}/{u} --system {u} --arm {n} --seed {s} --split test --device cuda:0 --out {p.results}/exam/answers{dev}",
              ("E3",))


def stage_judge(t, a, p):
    dev = " --dev" if p.smoke else ""
    t.segment("S1V3-J", "exam judgement of all units (CPU; families per system, double well by its own prereg)")
    t.add(f"python tools/physics_exam_v2/judge_exam.py --answers {p.results}/exam/answers --e2 {e2_root(p)} "
          f"--certification {p.results}/exam/certification --collapse {p.results}/collapse --expected "
          f"{p.results}/exam/expected.json --units {','.join(UNITS)} "
          f"--out {p.results}/exam/judgement{dev}", ("E3",))
    t.segment("S1V3-JS", "whole-frame summaries (CPU)")
    t.add(f"python tools/summarize_v7.py --results {results_root(p)} --output {results_root(p)}/summary-stage1v3")


def stage_pack(t, a, p):
    t.segment("S1V3-PK", "return pack (CPU): code pin, manifest, learning-curve decisions, calibration records, collapse "
              "table, certification records, judgement, summaries; checkpoints and features excluded")
    paths = [f"{p.results}/{x}" for x in ("code-pin", "manifest", "lc-decisions", "collapse", "exam/certification",
                                           "exam/judgement", "exam/expected.json")]
    paths += [f"{results_root(p)}/summary-stage1v3", f"{results_root(p)}/calibrate", f"{results_root(p)}/action-check"]
    pend = ()
    if "tabletop" in a.blocks:
        paths.append(f"{p.results}/tabletop-{root_tag()}/summary-stage1v3")
        # Codex STAGE1V3-fix2 P2-1: the smoke tabletop summary is blocked, so the pack that reads it waits as well
        pend = ("TT-SMOKE-SUBSET",) if p.smoke else ()
    t.add("python tools/pack_results.py pack " + " ".join(paths) + f" --output {p.results}/stage1v3-{p.name}.pack.sqlite "
          "--exclude '*.pt' --exclude '*.npy'", pend)


# ---------------------------------------------------------------- code pin (Stage 1 prereg v1.2 note seven, item 30)
R_TOPS = ("src/po_jepa", "configs")
R_FILES = ("run.py",)
R_GENERATED = ("configs/calibration/", "configs/coarse/", "configs/train/v7_calibration.yaml")


def in_r(name) -> bool:
    return ((name in R_FILES or any(name.startswith(top+"/") for top in R_TOPS))
            and not any(name.startswith(g) for g in R_GENERATED))


def result_sources(root=None) -> dict:
    root = ROOT if root is None else Path(root)
    names = [x for x in R_FILES if (root/x).is_file()]
    for top in R_TOPS:
        names += [q.relative_to(root).as_posix() for q in (root/top).rglob("*")
                  if q.is_file() and "__pycache__" not in q.parts and q.suffix != ".pyc"]
    return {n: hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sorted(set(names)) if in_r(n)}


def pin_sources(directory, root=None) -> str:
    """First call writes <dir>/sources.json; later calls fail on any difference. Also keeps a copy of MANIFEST.json."""
    root = ROOT if root is None else Path(root)
    sources = result_sources(root)
    if not sources:
        raise SystemExit(f"no result-relevant sources under {root}")
    d = Path(directory)
    pin = d/"sources.json"
    state = "written"
    if pin.exists():
        pinned = json.loads(pin.read_text(encoding="utf-8")).get("files_sha256")
        if type(pinned) is not dict or not pinned:
            raise SystemExit(f"{pin} has no files_sha256: not written by this tool")
        differ = sorted(k for k in set(pinned) | set(sources) if pinned.get(k) != sources.get(k))
        if differ:
            raise SystemExit(f"result-relevant sources differ from the Stage 1 pin ({pin}): {', '.join(differ)}. Go back to the "
                             "commit Stage 1 started on; do not delete the pin")
        state = "same"
    else:
        d.mkdir(parents=True, exist_ok=True)
        pin.write_text(json.dumps(dict(files_sha256=sources), indent=1, sort_keys=True), encoding="utf-8")
    mbytes = (root/"MANIFEST.json").read_bytes()
    copy = d/"manifests"/f"{hashlib.sha256(mbytes).hexdigest()}.json"
    if not copy.exists():
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(mbytes)
    return state


# ---------------------------------------------------------------- main
def parse_reserve(text, blocks) -> list:
    out = []
    for item in [x for x in text.split(",") if x]:
        parts = item.split(":")
        if len(parts) != 3 or not parts[2].isdigit():
            raise SystemExit(f"--reserve items are arm:unit:seed, cannot read {item!r}")
        name, unit, seed = parts[0], parts[1], int(parts[2])
        if name not in ARMS or not ARMS[name].comparator:
            raise SystemExit(f"--reserve takes comparator arms only ({', '.join(n for n, a in ARMS.items() if a.comparator)}), "
                             f"not {name}")
        if ARMS[name].block not in blocks:
            raise SystemExit(f"--reserve {item}: block {ARMS[name].block} is not in --blocks")
        if unit not in UNITS:
            raise SystemExit(f"--reserve {item}: unit must be one of {', '.join(UNITS)} (no replacement for the tabletop block)")
        if seed not in RESERVE_SEEDS:
            raise SystemExit(f"--reserve seeds are {', '.join(map(str, RESERVE_SEEDS))} in that order, not {seed}")
        if (name, unit, seed) in out:
            raise SystemExit(f"--reserve: {item} repeated")
        out.append((name, unit, seed))
    if not out:
        raise SystemExit("--reserve is empty")
    for name, unit, seed in out:
        if seed == RESERVE_SEEDS[1] and (name, unit, RESERVE_SEEDS[0]) in out:
            raise SystemExit(f"--reserve {name}:{unit}: one replacement at a time ({RESERVE_SEEDS[1]} only after the collapse "
                             f"table has settled {RESERVE_SEEDS[0]} and names {RESERVE_SEEDS[1]} as the next step)")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--pin-sources", metavar="DIR")
    p.add_argument("--write-manifest", metavar="DIR")
    p.add_argument("--write-expected", metavar="DIR")
    p.add_argument("--check-manifest", metavar="FILE", help="exit 1 unless FILE is the manifest of --blocks / --profile")
    p.add_argument("--write-contingency", metavar="FILE", help="manifest file: record that the first --drop-groups "
                   "contingency groups are cut")
    p.add_argument("--drop-groups", type=int)
    p.add_argument("--profile", choices=tuple(PROFILES), default="formal")
    p.add_argument("--blocks", default=",".join(DEFAULT_BLOCKS), help=f"comma-separated subset of {','.join(BLOCKS)}; "
                   "'required' is always included")
    p.add_argument("--reserve", help="replacement runs arm:unit:seed (printed by the collapse table); then only those runs")
    p.add_argument("--lc-decisions", metavar="DIR", help="directory of lc_decision_<system>.json (stages lc-next, "
                   "encode-final, train, collapse, answer)")
    p.add_argument("--draft", action="store_true")
    p.add_argument("--threads", type=int, help="PO_JEPA_THREADS for every line (CPU threads per process)")
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--results", help="results root (default: the profile's)")
    p.add_argument("--features", help="features root (default: the profile's)")
    p.add_argument("--upstream-root", default="../vjepa2")
    p.add_argument("--encoder", default="../checkpoints/vjepa2_1_vitg_384.pt")
    a = p.parse_args(argv)
    modes = (a.stage, a.pin_sources, a.write_manifest, a.write_expected, a.check_manifest, a.write_contingency)
    if sum(x is not None for x in modes) != 1:
        p.error("give exactly one of --stage, --pin-sources, --write-manifest, --write-expected, --check-manifest, "
                "--write-contingency")
    blocks = [b for b in a.blocks.split(",") if b]
    if not set(blocks) <= set(BLOCKS) or len(set(blocks)) != len(blocks):
        p.error(f"--blocks takes distinct items of {','.join(BLOCKS)}")
    a.blocks = [b for b in BLOCKS if b in set(blocks) | {"required"}]
    if a.shards < 1 or (a.threads is not None and a.threads < 1):
        p.error("--shards and --threads must be positive")
    prof = PROFILES[a.profile]
    if prof.smoke:
        a.blocks = list(BLOCKS)        # the smoke version runs every kind of arm once (incl. the 2x2 add-on calibration)
    if not prof.smoke and not {"required", "wm"} <= set(a.blocks):
        p.error("the formal manifest always holds the required arms and the same-tier JEPA-WM and DINO-WM (block wm)")
    if a.results or a.features:
        prof = Profile(prof.name, prof.updates, prof.seeds, prof.train_count, prof.eval_ids, a.results or prof.results,
                       a.features or prof.features, prof.smoke)
    if prof.smoke:
        # Codex STAGE1V3-1c F: check the EFFECTIVE roots (defaults included) after resolving links / junctions / '..'
        formal = [Path(x).resolve() for x in (PROFILES["formal"].results, PROFILES["formal"].features)]
        for given in (prof.results, prof.features):
            g = Path(given).resolve()
            if "smoke" not in g.name or any(g == f or f in g.parents or g in f.parents for f in formal):
                p.error(f"smoke roots must be separate folders named *smoke* outside the formal roots: {given} -> {g}")
    if a.pin_sources:
        print(f"stage 1 v3 result-relevant sources: {pin_sources(a.pin_sources)} ({a.pin_sources})")
        return
    if a.check_manifest:
        check_manifest(a.check_manifest, a.blocks, prof.name)
        print(f"execution manifest matches: {a.check_manifest}")
        return
    if a.write_contingency:
        if a.drop_groups is None:
            p.error("--write-contingency needs --drop-groups")
        cut = write_contingency(a.write_contingency, a.drop_groups)
        print(f"contingency recorded: {len(cut)} runs cut (first {a.drop_groups} groups)")
        return
    if a.write_manifest:
        print(f"stage 1 v3 execution manifest sha256 {write_manifest(a.write_manifest, a.blocks, prof.name)}")
        return
    if a.write_expected:
        path = Path(a.write_expected)/"expected.json"
        body = expected(a.blocks, prof.seeds)
        text = json.dumps(body, indent=1, sort_keys=True)
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != body:
            raise SystemExit(f"{path} exists and differs: the expectation list is fixed before training")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"stage 1 v3 exam expectation list: {path}")
        return
    t = Table(a.draft, a.threads)
    t.comment(f"Stage 1 v3 ({prof.name}): units {', '.join(f'{u} ({CODES[u]})' for u in UNITS)}; blocks {', '.join(a.blocks)}; "
              f"tier {TIER}, {prof.updates} updates, seeds {', '.join(map(str, prof.seeds))}, V-JEPA 2.1, {CONTEXT}-tick context "
              "(tabletop: v7 windows). Generated by tools/make_stage1_v3_jobs.py; docs/segments/STAGE1_V3.md.")
    if prof.smoke:
        t.comment("SMOKE PROFILE: end-to-end check of every step at toy size. Numbers are not results and never enter a report.")
    if a.stage != "pin":
        t.segment("S1V3-P0", "code pin and execution manifest check (CPU, FIRST)")
        t.add(f"python tools/make_stage1_v3_jobs.py --pin-sources {prof.results}/code-pin")
        t.add(f"python tools/make_stage1_v3_jobs.py --check-manifest {manifest_path(prof)} --blocks {','.join(a.blocks)}"
              + (" --profile smoke" if prof.smoke else ""))
    runs = parse_reserve(a.reserve, a.blocks) if a.reserve else manifest_runs(a.blocks, seeds=prof.seeds)
    if a.reserve and a.stage not in ("train", "collapse", "answer"):
        p.error("--reserve is used with stages train, collapse and answer only")
    counts = None
    if a.stage in ("encode-final", "reference", "train", "collapse", "answer"):
        counts = read_counts(a.lc_decisions, prof)
    if a.stage == "pin":
        stage_pin(t, a, prof)
    elif a.stage == "encode":
        stage_encode(t, a, prof)
    elif a.stage == "lc-ref":
        stage_lc_ref(t, a, prof)
    elif a.stage == "calibrate":
        stage_calibrate(t, a, prof, runs)
    elif a.stage == "lc":
        stage_lc(t, a, prof)
    elif a.stage == "lc-next":
        stage_lc_next(t, a, prof)
    elif a.stage == "encode-final":
        stage_encode(t, a, prof, counts, final=True)
    elif a.stage == "reference":
        stage_reference(t, a, prof, counts)
    elif a.stage == "exam-cert":
        stage_exam_cert(t, a, prof)
    elif a.stage == "train":
        stage_train(t, a, prof, counts, runs)
    elif a.stage == "collapse":
        stage_collapse(t, a, prof, counts, runs)
    elif a.stage == "answer":
        stage_answer(t, a, prof, counts, runs)
    elif a.stage == "judge":
        stage_judge(t, a, prof)
    elif a.stage == "pack":
        stage_pack(t, a, prof)
    print("\n".join(t.finish()))


if __name__ == "__main__":
    main()

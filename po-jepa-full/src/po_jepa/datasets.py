"""v7：当前数据集（物理系统 + 轨迹条数 + 划分）的唯一来源。

v6 及以前把"200 条、160/20/20"写死在十几处；v7 把它们集中到这里。
默认值（未设置环境变量时）就是 v6 的双势阱 200 条，因此 v6 的缓存、测试和结果都不受影响。

run.py 用 --system / --trajectories 设置环境变量 PO_JEPA_DATASET="<system>:<count>"，
子进程启动时读取一次；同一进程内不允许中途切换，避免一半代码用旧划分。
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path

ENV = "PO_JEPA_DATASET"
DEFAULT_SYSTEM = "double_well"
DEFAULT_COUNT = 200
# 登记的系统名；仿真与渲染见 po_jepa.systems。前 5 个是 v7 的场景；v8 新场景只能追加在末尾：
# 位置就是随机流里的系统序号（simulation.seed_entropy），插到中间会改掉 v7 场景的随机流。
SYSTEMS = ("double_well", "van_der_pol", "multi_particle", "advection_diffusion", "landscape",
           "gray_scott", "push",     # S20b：物理与渲染在 po_jepa.new_systems
           "pendulum", "bouncing_balls", "wave", "cart_pole", "spring_chain",   # S23b：二阶场景，物理与渲染在 po_jepa.second_order
           "tabletop",      # TT2：MuJoCo 桌面沙盒，物理与渲染在 po_jepa.tabletop（序号 12 = tabletop.SYSTEM_INDEX）
           # DSET1（物理学习数据集 P1，规格书 v1.0 §3.8）：规律审计系统按 physlaw.core.ORDER 的顺序追加，序号 13 起；
           # 后续阶段只能按 ORDER 接着往后追加（测试核 SYSTEMS[13:] 是 ORDER 的前缀）
           "oscillator_net", "forced_bodies",
           "unequal_collisions",     # DSET2（P2）：M3 不等质量碰撞（含 M3b），physlaw.collisions，序号 15
           # V14-integ（2026-12-18）：v1.4 新场景（V14-new 三个、V14-split 五个盘场景），只有 spec=4 数据集串。按 ORDER 的先后追加，
           # 但中间 ORDER 16–32 还没实现，所以这里的位置（16–23）不等于随机流序号（33–40）：规律审计系统的随机流序号一律取
           # physlaw.core.SYSTEM_INDEX（simulation.seed_entropy），M1–M3 两者相同（13–15），已登记的数据逐位不变
           "projectile", "spring_oscillator", "open_chain",
           "tilt_single_puck", "tilt_many_pucks", "push_single_puck", "push_all_pucks", "push_one_puck_of_many",
           # V14-rotation（2026-12-19，Jerry 12:52 UTC 卡上定乙）：转动系统的两个场景，位置 24–25，随机流序号 41–42（core.SYSTEM_INDEX）
           "fixed_axis_wheel", "rolling_incline")
# 允许的轨迹条数；划分固定为 80% / 10% / 10% 的完整轨迹，按编号顺序切。
# DATA8K（2026-12-04，Jerry 同意给规模阶梯加数据量对照）：8000 条不按 80/10/10 重切，而是“2000 条的数据集 + 只进训练段的 6000 条”：
# 编号 0…1999 和 2000 条数据集逐位相同（每条轨迹的随机流只由系统和编号决定，见 simulation.seed_entropy），验证段、测试段原样
# （1600…1799、1800…1999），新编号 2000…7999 全部是训练轨迹，训练段共 7600 条。所以 2000 条和 8000 条的模型在同一批验证、测试窗口上比。
COUNTS = (40, 200, 500, 2000, 8000)
LAW_SYSTEMS = SYSTEMS[13:]      # DSET1：规律审计系统（po_jepa.physlaw）
EXTENDED = {8000: 2000}     # 扩训练集的条数 → 沿用其验证段、测试段（和标定）的基础条数
# D5（2026-12-16 数据集与考卷排查报告）：500 条按 0…499 编号时，测试段 450–499 落在同一场景 2000 条数据集的训练段 0–1599 里
# （同一编号的轨迹逐位相同），拿 2000 条训练的模型考 500 条的测试段就是泄漏。子集写法 'scene:500of2000'（tag `scene-500of2000`）：
# 500 条从 2000 条的编号空间里取，每段取 2000 条数据集同名段的开头 —— 训练 0…399、验证 1600…1649、测试 1800…1849。
# 轨迹和 2000 条数据集的同编号逐位相同（随机流只由系统和编号决定），训练段 ⊂ 它的训练段、测试段 ⊂ 它的测试段。
# 段内条数和 500 条的普通数据集相同（400/50/50）。不写 of 的数据集一切照旧。
SUBSETS = {500: 2000}       # 子集的条数 → 编号空间（另一个登记过的条数）


class IdRanges(tuple):
    """几段连续编号拼成的只读序列（扩训练集的训练段：0…1599 加 2000…7999）。是 tuple，可迭代、取下标、比相等；
    `in` 按区间判断，不逐个比。"""

    def __new__(cls, *ranges: range):
        if not ranges or any(type(r) is not range or r.step != 1 or len(r) == 0 for r in ranges) or any(
                a.stop >= b.start for a, b in zip(ranges, ranges[1:])):
            raise ValueError("IdRanges 要若干个升序、互不相邻也不重叠的非空连续 range")
        self = super().__new__(cls, (t for r in ranges for t in r))
        self.ranges = ranges
        return self

    def __contains__(self, value) -> bool:
        return any(value in r for r in self.ranges)      # 和 range 的 `in` 同一判法（numpy 整数也收）


# TT8-fix1：训练各臂从一行查询读的最短未来 tick 数（DINO-WM、JEPA-WM 的 4 帧片段 = 3 个 tick；
# runtime/ac_training.WM_CLIP_FRAMES − 1，测试核两边一致）
BRANCH_SHORTEST_FUTURE = 3
_BRANCH_IDS = {}       # TT8：(system, count, variant) → 分支编号（DatasetSpec.branch_ids）
_BRANCH_SETS = {}      # TT8：同上，frozenset（check_id 用）
_FIRST_DIFF = {}       # TT8：(system, count, variant) → {分支编号: 第一处不同动作的 tick}
_OVERRIDE_SETS = {}    # P2：训练编号覆盖的 frozenset 缓存


def _check_train_override(spec) -> None:
    """P2：训练编号覆盖只接 2000 条的 v1.4 登记数据集（规律审计系统 spec=4 或主场景 schedule=v14），不接子集、扩训练集、成对
    分支；编号是升序、不重复的整数，全部在 v1.4 的训练编号块里（0…1599 或 100000 起，physlaw.textbook.train_ids）。"""
    from .physlaw import textbook
    ids = spec.train_override
    if spec.count != 2000 or spec.id_space is not None or spec.base is not None or spec.paired:
        raise ValueError("a training-id override needs a plain 2000-trajectory dataset")
    if not v14_registered(spec):
        raise ValueError(f"a training-id override is only for the v1.4 registered datasets (spec=4 / schedule=v14), not {spec.tag}")
    if (type(ids) is not tuple or not ids or any(type(t) is not int for t in ids) or list(ids) != sorted(set(ids))
            or any(textbook.split_of(t) != "train" for t in ids)):
        raise ValueError("training-id override: a nonempty ascending tuple of distinct ints from the v1.4 training blocks "
                         "(0–1599, 100000…)")


def _check_eval_override(spec) -> None:
    """P2: the validation / test override is two nonempty ascending tuples of distinct ints from the v1.4 validation and
    test blocks (1600-1799 and 200000.., 1800-1999 and 210000.., physlaw.textbook.split_of), on a plain 2000-trajectory
    v1.4 registered dataset."""
    from .physlaw import textbook
    if spec.count != 2000 or spec.id_space is not None or spec.base is not None or spec.paired or not v14_registered(spec):
        raise ValueError(f"an evaluation-id override is only for the plain 2000-trajectory v1.4 registered datasets, not {spec.tag}")
    pair = spec.eval_override
    if type(pair) is not tuple or len(pair) != 2 or any(
            type(ids) is not tuple or not ids or any(type(t) is not int for t in ids) or list(ids) != sorted(set(ids))
            or any(textbook.split_of(t) != split for t in ids) for ids, split in zip(pair, ("validation", "test"))):
        raise ValueError("evaluation-id override: (validation ids, test ids), each a nonempty ascending tuple of distinct ints "
                         "from the v1.4 validation / test blocks")


def _runs(ids) -> list:
    """升序编号 → 若干连续 range（IdRanges 要互不相邻的段，相邻的合并）。"""
    out = []
    for t in ids:
        if out and t == out[-1].stop:
            out[-1] = range(out[-1].start, t+1)
        else:
            out.append(range(t, t+1))
    return out


@dataclass(frozen=True)
class DatasetSpec:
    """系统名、总条数与三段划分（按编号连续切分，划分单位是完整轨迹）。"""
    system: str
    count: int
    # v7 可调数据集：规范化的调节项字符串（见 po_jepa.variants），空 = 基础场景
    variant: str = ""
    # D5：子集的编号空间（SUBSETS）；None = 普通数据集，编号 0…count−1。参与相等比较、不参与 hash（Codex CTX2 P2-1）：普通数据集的
    # hash 和加这一项以前相同（仍是 (system, count, variant) 的 hash）；子集和同条数的普通数据集 hash 相同但不相等
    id_space: int | None = field(default=None, hash=False)
    # P2（2026-12-20，每场景训练条数放开）：训练段换成这一组编号（升序；v1.4 的编号规则 physlaw.textbook.train_ids：0…1599 再
    # 100000…，或多场景生成器按场景过滤后的编号）。None = 原来的训练段。验证段、测试段、tag 和标定标签都不变（特征目录、标定
    # 照旧共用，同 DATA8K）；参与相等比较、不参与 hash。只由 PO_JEPA_SCENE_TRAIN_COUNTS 在启动时设（apply_train_counts）
    train_override: tuple | None = field(default=None, hash=False)
    # P2：冒烟档（只用于端到端冒烟，不进任何正式结果）：验证段、测试段各只取开头 eval_count 条（1600…, 1800…）。
    # 只由 PO_JEPA_SMOKE_EVAL_COUNT 在启动时设；None = 照旧 200 / 200
    eval_count: int | None = field(default=None, hash=False)
    # P2 (2026-12-20, option C): multi-scene generators (textbook.MULTI_SCENE) take 1600 / 200 / 200 ids per scene from the
    # split table configs/splits/multi_scene_ids.json; (validation ids, test ids) = the sorted union over the scenes (first
    # m per scene in the smoke tier). None = the contiguous 1600-1799 / 1800-1999 segments. Set only at startup
    # (apply_startup_splits); takes precedence over eval_count for the id ranges.
    eval_override: tuple | None = field(default=None, hash=False)

    def __post_init__(self):
        if self.system not in SYSTEMS:
            raise ValueError(f"unknown system {self.system!r}; registered: {SYSTEMS}")
        if type(self.count) is not int or self.count not in COUNTS:
            raise ValueError(f"trajectory count must be one of {COUNTS}")
        if self.system in LAW_SYSTEMS and self.count != 2000:
            # DSET1：规律审计系统每个数据集固定 2000 条（0–1599 / 1600–1799 / 1800–1999），测试件只用 1800–1999（规格书 §3.8，排查 D5）
            raise ValueError(f"{self.system} 是规律审计系统：条数只能是 2000")
        from . import variants
        if variants.format(self.system, variants.parse(self.system, self.variant)) != self.variant:
            raise ValueError(f"调节项须写成规范形式：{variants.format(self.system, variants.parse(self.system, self.variant))!r}")
        if self.system == "tabletop" and variants.parse(self.system, self.variant).pairs and self.count in EXTENDED:
            raise ValueError("pairs=1 不接扩训练集（DATA8K）的条数")
        if self.id_space is not None and (type(self.id_space) is not int or SUBSETS.get(self.count) != self.id_space):
            raise ValueError(f"子集只登记了 {', '.join(f'{c}of{n}' for c, n in SUBSETS.items())}")
        if self.train_override is not None:
            _check_train_override(self)
        if self.eval_count is not None:
            if type(self.eval_count) is not int or not 1 <= self.eval_count <= self.count//10 or not v14_registered(self) \
                    or self.count != 2000:
                raise ValueError("the smoke evaluation count is for the 2000-trajectory v1.4 registered datasets, 1…200")
        if self.eval_override is not None:
            _check_eval_override(self)

    @property
    def subset_kwargs(self) -> dict:
        """派生同编号空间的数据集时传给 DatasetSpec 的关键字：普通数据集是空字典（调用形式和 D5 以前一样），子集是 {"id_space": …}。"""
        return {} if self.id_space is None else {"id_space": self.id_space}

    @property
    def knobs(self):
        """解析后的调节项（po_jepa.variants.Variant）。"""
        from . import variants
        return variants.parse(self.system, self.variant)

    @property
    def base_count(self) -> int | None:
        """扩训练集（DATA8K）时沿用其验证段、测试段和标定的基础条数（8000 → 2000）；普通数据集是 None。"""
        return EXTENDED.get(self.count)

    @property
    def base(self) -> "DatasetSpec | None":
        """扩训练集时的基础数据集（同系统、同调节项、base_count 条）；普通数据集是 None。"""
        return None if self.base_count is None else DatasetSpec(self.system, self.base_count, self.variant)

    @property
    def paired(self) -> bool:
        """TT8：训练段带 TT7 的成对样本分支（tabletop 的调节项 pairs=1）。"""
        return self.system == "tabletop" and bool(self.knobs.pairs)

    @property
    def branch_ids(self) -> tuple:
        """TT8：训练段里的成对样本分支编号（升序）：每条被配对的训练母轨迹 p（0…base_train−1，tabletop.is_paired）一条，
        编号 tabletop.BRANCH_ID_BASE + p。不带 pairs 的数据集是空元组。只用 numpy（配对计划流和 tabletop.py 里的验收表）。"""
        if not self.paired:
            return ()
        key = self._pair_key()
        if key not in _BRANCH_IDS:
            from . import tabletop
            _BRANCH_IDS[key] = tuple(tabletop.branch_id(p) for p in range(self.base_train) if tabletop.is_paired(p))
        return _BRANCH_IDS[key]

    def _pair_key(self) -> tuple:
        """TT8-fix1（Codex TT8 P2）：分支缓存的键带上 tabletop 的配对表和验收表（tabletop.pair_table_token），
        同一进程里换了表，缓存不会返回旧表的结果。"""
        from . import tabletop
        return (self.system, self.count, self.variant, tabletop.pair_table_token())

    def _branch_set(self) -> frozenset:
        key = self._pair_key()
        if key not in _BRANCH_SETS:
            _BRANCH_SETS[key] = frozenset(self.branch_ids)
        return _BRANCH_SETS[key]

    def branch_first_diff(self, trajectory_id: int) -> int:
        """TT8：分支第一处与母轨迹下达动作不同的 tick d（tabletop.first_diff_tick；tabletop 的执行动作就是下达动作）。
        分支的状态、画面在 tick d 开始之前与母轨迹逐位相同。"""
        if type(trajectory_id) is not int or trajectory_id not in self._branch_set():
            raise ValueError(f"{trajectory_id} is not a branch id of {self.tag}")
        key = self._pair_key()
        table = _FIRST_DIFF.setdefault(key, {})
        if trajectory_id not in table:
            from . import tabletop
            parent = tabletop.parent_of(trajectory_id)
            d = tabletop.first_diff_tick(tabletop.segments_to_actions(tabletop.dataset_segments(parent)),
                                         tabletop.segments_to_actions(tabletop.dataset_segments(trajectory_id)))
            if d is None:
                raise ValueError(f"branch {trajectory_id} repeats its parent's actions")
            table[trajectory_id] = d
        return table[trajectory_id]

    def window_allowed(self, trajectory_id: int, start_tick: int, duration_ticks) -> bool:
        """TT8（Jerry 2026-12-17 19:09 卡 1 甲）：训练抽样能不能用这一行查询。分支只取未来跨过第一处不同动作的窗口。
        所有臂读同一行查询（轨迹, t0, T），但读的未来长度不同：PO-JEPA 等按 T（目标第 t0+T 帧），V-JEPA 2-AC 固定读 9 帧
        （8 tick），DINO-WM、JEPA-WM 固定读 4 帧（3 tick，runtime/ac_training.WM_CLIP_FRAMES）。TT8-fix1（Codex TT8 P1-1）：
        要对每个臂都不是重复样本，取最短的那个：t0 + min(T, BRANCH_SHORTEST_FUTURE) > d（d = branch_first_diff）。
        不满足时，至少有一个臂读到的片段（画面、动作、目标）与母轨迹同一片段逐位相同。母轨迹和其他编号照旧可用。"""
        self.check_id(trajectory_id)
        # P2-fix1 (Codex P2-1 P1): only a real paired branch has the first-difference rule; a legal training-extension id
        # (100000.., per-scene / longer training sets of the v1.4 datasets) is an ordinary trajectory
        if trajectory_id < self.count or not self.paired or trajectory_id not in self._branch_set():
            return True
        return start_tick+min(duration_ticks, BRANCH_SHORTEST_FUTURE) > self.branch_first_diff(trajectory_id)

    def trajectory_ids(self) -> list:
        """全部轨迹编号（升序）：0…count−1（D5 子集是它的三段），带 pairs 时再加分支编号。编码、汇总按它列轨迹。"""
        if self._custom:   # P2
            return [*self._custom_range("train"), *self._custom_range("validation"), *self._custom_range("test")]
        return list(self.ids)+list(self.branch_ids)

    @property
    def base_train(self) -> int:
        """编号 0…count−1 里训练段的条数（不含分支）。"""
        if self.base is not None:
            return self.count-self.validation-self.test
        return self.count*8//10

    @property
    def train(self) -> int:
        """训练段条数；TT8：带 pairs 时含分支；P2：有训练编号覆盖时是覆盖的条数。"""
        if self.train_override is not None:
            return len(self.train_override)
        return self.base_train+len(self.branch_ids)

    @property
    def validation(self) -> int:
        if self.base is not None:
            return self.base.validation
        if self.eval_override is not None:
            return len(self.eval_override[0])     # P2 multi-scene table
        if self.eval_count is not None:
            return self.eval_count            # P2 冒烟档
        return self.count//10

    @property
    def test(self) -> int:
        if self.base is not None:
            return self.base.test
        if self.eval_override is not None:
            return len(self.eval_override[1])     # P2 multi-scene table
        if self.eval_count is not None:
            return self.eval_count            # P2 冒烟档
        return self.count-self.base_train-self.validation

    @property
    def _custom(self) -> bool:
        """P2：训练编号覆盖或冒烟档打开（编号集合不再是 0…count−1 的连续三段）。"""
        return self.train_override is not None or self.eval_count is not None or self.eval_override is not None

    def _custom_range(self, split: str) -> range | IdRanges:
        a = self.base_train
        if split == "train":
            return IdRanges(*_runs(self.train_override)) if self.train_override is not None else range(0, a)
        if split in ("validation", "test") and self.eval_override is not None:
            return IdRanges(*_runs(self.eval_override[split == "test"]))      # P2 multi-scene table
        if split == "validation":
            return range(a, a+self.validation)
        if split == "test":
            start = a+self.count//10
            return range(start, start+self.test)
        raise ValueError("split must be train/validation/test")

    def split_range(self, split: str) -> range | IdRanges:
        """train/validation/test 对应的编号：普通数据集是连续区间；扩训练集的训练段是基础训练段加 base_count 以后的全部编号
        （IdRanges），验证段、测试段就是基础数据集的那两段。"""
        if self.base is not None:
            if split == "train":
                return IdRanges(self.base.split_range("train"), range(self.base.count, self.count))
            return self.base.split_range(split)
        if self.id_space is not None:
            # D5：编号空间那份数据集同名段的开头，长度是本数据集的段长
            start = DatasetSpec(self.system, self.id_space, self.variant).split_range(split).start
            return range(start, start+{"train": self.base_train, "validation": self.validation, "test": self.test}[split])
        if self._custom:
            return self._custom_range(split)          # P2：训练编号覆盖 / 冒烟档
        a, b = self.base_train, self.base_train+self.validation
        if split == "train":
            if self.branch_ids:
                return IdRanges(range(0, a), *_runs(self.branch_ids))
            return range(0, a)
        if split == "validation":
            return range(a, b)
        if split == "test":
            return range(b, self.count)
        raise ValueError("split must be train/validation/test")

    def split_for(self, trajectory_id: int) -> str:
        self.check_id(trajectory_id)
        if self._custom:                      # P2：训练编号覆盖 / 冒烟档（check_id 已核编号是这三段之一）
            if trajectory_id in self._custom_range("validation"):
                return "validation"
            return "test" if trajectory_id in self._custom_range("test") else "train"
        if self.id_space is not None:         # D5：子集的编号落在编号空间的三段里（check_id 已核）
            return next(name for name in ("train", "validation", "test") if trajectory_id in self.split_range(name))
        if trajectory_id >= self.count:
            return "train"                    # TT8：分支编号（check_id 已核它是本数据集的分支）
        if self.base is not None:
            return "train" if trajectory_id >= self.base.count else self.base.split_for(trajectory_id)
        return ("train" if trajectory_id < self.base_train
                else "validation" if trajectory_id < self.base_train+self.validation else "test")

    def train_id(self, index: int) -> int:
        """训练段里第 index 条（0…train−1）的轨迹编号。训练抽样先在 [0, train) 抽下标再换成编号：普通数据集就是 index 本身
        （抽样序列和以前逐位相同），扩训练集跳过验证段、测试段。"""
        if type(index) is not int or not 0 <= index < self.train:
            raise ValueError(f"training index must be an integer in [0,{self.train-1}]")
        if self.train_override is not None:
            return self.train_override[index]          # P2：覆盖的训练编号（升序）
        if index >= self.base_train:
            return self.branch_ids[index-self.base_train]     # TT8：母轨迹在前，分支在后（同一母轨迹顺序）
        if self.base is not None and index >= self.base.train:
            return index+self.base.validation+self.base.test
        return index

    @property
    def calibration_tag(self) -> str:
        """标定文件名用的数据集标签：扩训练集沿用基础数据集的标定（同一组 σ_z、λ，只有训练数据不同），普通数据集就是 tag。"""
        return self.tag if self.base is None else self.base.tag

    def check_id(self, trajectory_id: int) -> None:
        if self._custom:
            # P2：只收这次的训练编号（覆盖的编号，或原训练段）和验证段、测试段（冒烟档只收开头几条）；别的编号不属于这个数据集
            train = (trajectory_id in self._override_set() if self.train_override is not None
                     else 0 <= trajectory_id < self.base_train) if type(trajectory_id) is int else False
            if type(trajectory_id) is not int or not (train or trajectory_id in self._custom_range("validation")
                                                      or trajectory_id in self._custom_range("test")):
                raise ValueError(f"trajectory_id {trajectory_id!r} is not a training id of this run's {self.tag} "
                                 f"({self.train} training ids) nor in its validation / test segments")
            return
        if self.id_space is not None:
            if type(trajectory_id) is not int or trajectory_id not in self.ids:
                raise ValueError(f"trajectory_id must be an integer in {self.tag}'s segments "
                                 + ", ".join(f"[{r.start},{r.stop-1}]" for r in self.ids.ranges))
            return
        if type(trajectory_id) is not int:
            raise ValueError(f"trajectory_id must be an integer in [0,{self.count-1}]")
        if 0 <= trajectory_id < self.count:
            return
        if self.paired and trajectory_id in self._branch_set():
            return                            # TT8：本数据集训练段的成对样本分支
        raise ValueError(f"trajectory_id must be an integer in [0,{self.count-1}]"
                         + (" or a branch id of this dataset" if self.paired else ""))

    def _override_set(self) -> frozenset:
        key = (self.system, self.count, self.variant, self.train_override)
        if key not in _OVERRIDE_SETS:
            _OVERRIDE_SETS[key] = frozenset(self.train_override)
        return _OVERRIDE_SETS[key]

    @property
    def ids(self) -> range | IdRanges:
        """全部轨迹编号（升序）：普通数据集、扩训练集是 0…count−1；D5 子集是三段拼起来（IdRanges）。"""
        if self.id_space is None:
            return range(self.count)
        return IdRanges(*(self.split_range(name) for name in ("train", "validation", "test")))

    @property
    def is_v6_default(self) -> bool:
        """v6 原始数据（双势阱 200 条）：沿用 v6 的缓存格式和来源核验。"""
        return self.system == DEFAULT_SYSTEM and self.count == DEFAULT_COUNT and not self.variant

    @property
    def scene(self) -> str:
        """场景名（系统 + 调节项），不含条数。"""
        return self.system if not self.variant else f"{self.system}~{self.variant}"

    @property
    def size(self) -> str:
        """条数的写法：普通数据集是 count，D5 子集是 `<count>of<id_space>`（tag、混合数据清单、PO_JEPA_DATASET 同一写法）。"""
        return str(self.count) if self.id_space is None else f"{self.count}of{self.id_space}"

    @property
    def tag(self) -> str:
        return f"{self.scene}-{self.size}"


def parse(value: str | None) -> DatasetSpec:
    if not value:
        return DatasetSpec(DEFAULT_SYSTEM, DEFAULT_COUNT)
    scene, sep, size = value.rpartition(":")
    count, of, space = size.partition("of")
    if not sep or not count.isdigit() or (of and not space.isdigit()):
        raise ValueError(f"{ENV} must look like 'double_well:2000', 'double_well~gain=2:2000' or 'double_well:500of2000', got {value!r}")
    system, _, knobs = scene.partition("~")
    from . import variants
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}; registered: {SYSTEMS}")
    return DatasetSpec(system, int(count), variants.format(system, variants.parse(system, knobs)), int(space) if of else None)


_ACTIVE = parse(os.environ.get(ENV))


def active() -> DatasetSpec:
    """当前进程的数据集；只在启动时从环境变量读取一次。"""
    return _ACTIVE


def _set_for_tests(spec: DatasetSpec) -> DatasetSpec:
    """仅供测试切换；返回旧值以便恢复。正式入口只用环境变量。"""
    global _ACTIVE
    old, _ACTIVE = _ACTIVE, spec
    return old


# CTX 混合数据（2026-12-15，统一方案 §4.4“经典力学联合训练”；docs/segments/CTX.md §3）：PO_JEPA_MIXTURE=<名字> 时训练序列在
# configs/mixture/<名字>.yaml 列出的几个数据集之间轮流抽窗口。默认不设，一切和以前相同。
# - 第一个数据集是“锚”：进程的 active() 必须就是它（run.py 按它设 PO_JEPA_DATASET），不在混合读取路径上的代码（快照、σ_z 以外的
#   单数据集工具）照旧只读锚数据集；
# - 读某个数据集的窗口时在 scoped(spec) 里读（划分、控制随机流、缓存核验都按那个数据集），特征根目录是 <--features-root>/<数据集 tag>；
# - 标定文件名的数据集标签是 mix-<名字>（Mixture.tag）。
MIXTURE_ENV = "PO_JEPA_MIXTURE"
MIXTURE_DIR = Path(__file__).resolve().parents[2]/"configs/mixture"


@dataclass(frozen=True)
class Mixture:
    """混合数据：名字和组成它的数据集（顺序固定，第一个是锚）。"""
    name: str
    components: tuple

    def __post_init__(self):
        if not self.name or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for ch in self.name):
            raise ValueError("mixture names use lowercase letters, digits, '-' and '_'")
        if len(self.components) < 2 or any(not isinstance(c, DatasetSpec) for c in self.components):
            raise ValueError("a mixture lists at least two datasets")
        if len({c.tag for c in self.components}) != len(self.components):
            raise ValueError("a mixture lists each dataset once")
        if any(c.base is not None for c in self.components):
            raise ValueError("extended training sets (8000) do not enter a mixture")

    @property
    def tag(self) -> str:
        return f"mix-{self.name}"

    def component(self, tag: str) -> DatasetSpec:
        for c in self.components:
            if c.tag == tag:
                return c
        raise ValueError(f"{tag!r} is not a dataset of the mixture {self.name!r}")


def load_mixture(name: str) -> Mixture:
    """读 configs/mixture/<name>.yaml：schema_version 1、name 和文件名相同、datasets 是 'system~knobs:count' 的列表（规范写法）。"""
    from . import stage1_systems
    if name in stage1_systems.UNITS:
        # P2：Stage 1 的系统级训练（--physics-system）：清单是 po_jepa.stage1_systems 的表，不读 yaml（同名 yaml 不许有）
        if (MIXTURE_DIR/f"{name}.yaml").exists():
            raise ValueError(f"{name} is a Stage 1 physics system; remove configs/mixture/{name}.yaml")
        return stage1_systems.mixture(name)
    import yaml
    path = MIXTURE_DIR/f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"unknown mixture {name!r}: no {path}")
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema_version") != 1 or record.get("name") != name
            or not isinstance(record.get("datasets"), list)):
        raise ValueError(f"{path.name} needs schema_version 1, name {name!r} and a datasets list")
    specs = tuple(parse(entry) for entry in record["datasets"])
    for entry, spec in zip(record["datasets"], specs):
        canonical = f"{spec.scene}:{spec.size}"
        if entry != canonical:
            raise ValueError(f"{path.name}: write {entry!r} in the canonical form {canonical!r}")
    return Mixture(name, specs)


_MIXTURE = load_mixture(os.environ[MIXTURE_ENV]) if os.environ.get(MIXTURE_ENV) else None


# P2（2026-12-20）：每场景训练条数（学习曲线、冒烟、定条数）。PO_JEPA_SCENE_TRAIN_COUNTS="<键>=<n>,…"：
# - 键是生成器名（单场景生成器：训练编号 = physlaw.textbook.train_ids(n)，0…1599 再 100000 起的前 n 个），
# - 或 "<生成器>/<场景>"（多场景生成器 unequal_collisions、oscillator_net：轨迹内抽场景，生成后验收重抽时场景可能变，所以按编码
#   缓存里每条 manifest 的 controls.schedule.generator_scene_id 过滤：生成器训练编号序列里场景是它的前 n 条）；同一生成器的
#   场景要么全写、要么全不写（全不写 = 整个生成器前 1600 条，不过滤）。场景标签从 PO_JEPA_FEATURES_ROOT（run.py 设成
#   --features-root）下的 <数据集 tag>/<编号>/manifest.json 读（没开混合数据时是根目录本身）。
# - 没写的数据集照旧（训练段 0…1599）。验证段、测试段、tag、标定标签都不变。只接 v1.4 的登记数据集。
TRAIN_COUNTS_ENV = "PO_JEPA_SCENE_TRAIN_COUNTS"
FEATURES_ROOT_ENV = "PO_JEPA_FEATURES_ROOT"


def parse_train_counts(text: str | None) -> dict:
    """'a=200,b/x=100' → {'a': 200, 'b/x': 100}；空 → {}。"""
    out = {}
    for item in filter(None, (text or "").split(",")):
        key, sep, value = item.partition("=")
        if not sep or not key or not value.isdigit() or key in out or int(value) < 1:
            raise ValueError(f"{TRAIN_COUNTS_ENV} must look like 'tilt_single_puck=200,unequal_collisions/two_disc=100', got {text!r}")
        out[key] = int(value)
    return out


def format_train_counts(counts: dict) -> str:
    return ",".join(f"{k}={counts[k]}" for k in sorted(counts))


def _scene_label(root: Path, spec: "DatasetSpec", trajectory_id: int) -> str | None:
    """编码缓存里这条轨迹的场景（generator_scene_id 的后缀）；没编码时 None。"""
    import json
    path = root/f"{trajectory_id:04d}"/"manifest.json"
    if not path.is_file():
        return None
    m = json.loads(path.read_bytes())
    if m.get("system") != spec.system or m.get("variant", "") != spec.variant or m.get("trajectory_id") != trajectory_id:
        raise ValueError(f"{path}: manifest is not {spec.tag} id {trajectory_id}")
    sid = ((m.get("controls") or {}).get("schedule") or {}).get("generator_scene_id")
    if not isinstance(sid, str) or not sid.startswith(f"{spec.system}/"):
        raise ValueError(f"{path}: no generator_scene_id of {spec.system} in controls.schedule")
    return sid.split("/", 1)[1]


# P2 (2026-12-20, Jerry option C): the multi-scene generators (textbook.MULTI_SCENE: unequal_collisions, oscillator_net) give
# every scene 1600 / 200 / 200 ids; the ids come from the split table {generator: {scene: {train, validation, test}}}
# (seg/SPLIT-mixed-scenes, textbook.scene_ids). The table replaces the scene labels of the encoded manifests (no features root).
SCENE_TABLE = Path(__file__).resolve().parents[2]/"configs"/"splits"/"multi_scene_ids.json"
SCENE_TABLE_ENV = "PO_JEPA_MULTI_SCENE_TABLE"      # another table file (tests, subprocess checks)
_SCENE_TABLES = {}


def scene_table() -> dict:
    """The checked multi-scene split table {generator: {scene: {split: tuple of ids}}} (read once per path)."""
    import json
    from .physlaw import textbook
    path = Path(os.environ.get(SCENE_TABLE_ENV) or SCENE_TABLE)
    if str(path) in _SCENE_TABLES:
        return _SCENE_TABLES[str(path)]
    if not path.is_file():
        raise FileNotFoundError(f"the multi-scene split table {path} is missing: the v1.4 datasets of "
                                f"{', '.join(textbook.MULTI_SCENE)} take their per-scene train / validation / test ids from it "
                                "(configs/splits/multi_scene_ids.json from seg/SPLIT-mixed-scenes)")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set(textbook.MULTI_SCENE):
        raise ValueError(f"{path}: needs exactly the generators {sorted(textbook.MULTI_SCENE)}")
    table = {}
    for gen, scenes in raw.items():
        catalog = {s.scene for s in textbook.SCENES if s.generator == gen and s.scene is not None}
        if not isinstance(scenes, dict) or set(scenes) != catalog:
            raise ValueError(f"{path}: {gen} needs exactly the catalog scenes {sorted(catalog)}")
        seen, table[gen] = set(), {}
        for scene, splits in scenes.items():
            if not isinstance(splits, dict) or set(splits) != {"train", "validation", "test"}:
                raise ValueError(f"{path}: {gen}/{scene} needs train, validation and test")
            row = {}
            for split, ids in splits.items():
                need = textbook.SCENE_SPLIT[split]
                # LC2-fix3: strictly increasing (each list is the scene's prefix of split_order; train_prefix_length
                # takes ids[n-1] as the scene's last id, so a reordered list would give a prefix missing some ids)
                if (not isinstance(ids, list) or any(type(t) is not int for t in ids) or ids != sorted(set(ids))
                        or (len(ids) < need if split == "train" else len(ids) != need)
                        or any(textbook.split_of(t) != split for t in ids) or seen & set(ids)):
                    raise ValueError(f"{path}: {gen}/{scene} {split}: needs {'at least ' if split == 'train' else ''}{need} "
                                     f"distinct, strictly increasing {split} ids not used by another scene")
                seen |= set(ids)
                row[split] = tuple(ids)
            table[gen][scene] = row
    _SCENE_TABLES[str(path)] = table
    return table


def multi_scene(spec: "DatasetSpec") -> bool:
    """P2: a plain 2000-trajectory v1.4 registered dataset of a multi-scene generator (its ids come from scene_table)."""
    from .physlaw import textbook
    return (spec.system in textbook.MULTI_SCENE and spec.count == 2000 and spec.id_space is None and spec.base is None
            and v14_registered(spec))


def multi_scene_ids(spec: "DatasetSpec", counts: dict, smoke: int | None = None) -> tuple:
    """(train, validation, test) ids of a multi-scene dataset: the sorted union over its scenes of the table lists; a
    per-scene count '<generator>/<scene>=n' takes the first n of that scene's train list (every scene or none), the smoke
    tier the first `smoke` of each scene's validation and test lists. A bare '<generator>=n' is an error."""
    table = scene_table()[spec.system]
    if spec.system in counts:
        raise ValueError(f"{spec.system} draws its scene per trajectory: give per-scene counts "
                         f"{', '.join(f'{spec.system}/{s}=n' for s in sorted(table))}, not {spec.system}={counts[spec.system]}")
    wanted = {k.split("/", 1)[1]: n for k, n in counts.items() if k.startswith(f"{spec.system}/")}
    if wanted and set(wanted) != set(table):
        raise ValueError(f"{spec.system}: per-scene counts must name every training scene {sorted(table)}, got {sorted(wanted)}")

    def take(scene, split, n):
        ids = table[scene][split]
        if n is not None and n > len(ids):
            raise ValueError(f"{spec.system}/{scene}: {n} {split} ids asked, the split table has {len(ids)}")
        return ids if n is None else ids[:n]
    return (tuple(sorted(t for scene in table for t in take(scene, "train", wanted.get(scene)))),
            tuple(sorted(t for scene in table for t in take(scene, "validation", smoke))),
            tuple(sorted(t for scene in table for t in take(scene, "test", smoke))))


def train_prefix_length(system: str, per_scene: dict | None = None) -> int:
    """P2-fix1 (finalize inventory rule, docs/segments/P2_SYSTEM_TRAINING.md): the encoded training inventory of a
    multi-scene generator is the generator-order prefix textbook.train_ids(N) (a superset), where N is the smallest prefix
    that contains the first n_s training ids of every scene s per configs/splits/multi_scene_ids.json. per_scene maps every
    scene (or '<generator>/<scene>', the parse_train_counts keys) to n_s; None = each scene's whole table list."""
    from .physlaw import textbook
    if system not in textbook.MULTI_SCENE:
        raise ValueError(f"{system} is not a multi-scene generator: its training prefix is textbook.train_ids(n)")
    table = scene_table()[system]
    wanted = ({s: len(row["train"]) for s, row in table.items()} if per_scene is None else
              {(k.split("/", 1)[1] if k.startswith(f"{system}/") else k): n for k, n in per_scene.items()})
    if set(wanted) != set(table):
        raise ValueError(f"{system}: per-scene counts must name every training scene {sorted(table)}, got {sorted(wanted)}")
    last = -1
    for scene, n in wanted.items():
        ids = table[scene]["train"]
        if type(n) is not int or not 1 <= n <= len(ids):
            raise ValueError(f"{system}/{scene}: {n} train ids asked, the split table has {len(ids)}")
        t = ids[n-1]
        last = max(last, t-textbook.TRAIN.start if t in textbook.TRAIN else len(textbook.TRAIN)+t-textbook.EXTENSION.start)
    return last+1


def apply_encode_prefix(n_prefix: int | None) -> "DatasetSpec":
    """P2-fix1: tools/encode_v7.py on a multi-scene v1.4 dataset encodes (and finalize records) the training inventory
    textbook.train_ids(N), N = n_prefix (encode_v7 --train-count) or train_prefix_length over the whole table lists;
    validation / test stay exactly the per-scene lists. Sets and returns active()."""
    global _ACTIVE
    from dataclasses import replace
    from .physlaw import textbook
    if _MIXTURE is not None or not multi_scene(_ACTIVE):
        raise ValueError("the generator-prefix training inventory is for one multi-scene v1.4 registered dataset")
    n = train_prefix_length(_ACTIVE.system) if n_prefix is None else n_prefix
    _ACTIVE = replace(_ACTIVE, train_override=textbook.train_ids(n))
    return _ACTIVE


def resolve_train_ids(spec: "DatasetSpec", counts: dict) -> tuple | None:
    """spec 的训练编号覆盖（None = 一场景生成器没写）。counts 是 parse_train_counts 的结果。多场景生成器的编号来自
    scene_table（multi_scene_ids，没写时是各场景表里的全部训练编号），一场景生成器是 textbook.train_ids(n)。"""
    from .physlaw import textbook
    if multi_scene(spec):
        return multi_scene_ids(spec, counts)[0]
    if any(k.startswith(f"{spec.system}/") for k in counts):
        raise ValueError(f"{spec.system} is not a multi-scene v1.4 generator here: write {spec.system}=n")
    if spec.system in counts:
        return textbook.train_ids(counts[spec.system])
    return None


def _startup_spec(spec: "DatasetSpec", counts: dict, smoke: int | None) -> "DatasetSpec":
    from dataclasses import replace
    if multi_scene(spec):
        train, validation, test = multi_scene_ids(spec, counts, smoke)
        return replace(spec, train_override=train, eval_override=(validation, test), eval_count=smoke)
    if smoke is not None:
        spec = replace(spec, eval_count=smoke)
    ids = resolve_train_ids(spec, counts)
    return spec if ids is None else replace(spec, train_override=ids)


def apply_startup_splits(counts: dict, smoke: int | None) -> None:
    """启动时把训练编号覆盖、冒烟档和多场景划分表装到 active() 和混合数据的各数据集上；有没用上的键就报错。"""
    global _ACTIVE, _MIXTURE
    specs = _MIXTURE.components if _MIXTURE is not None else (_ACTIVE,)
    used, out = set(), []
    for spec in specs:
        out.append(_startup_spec(spec, counts, smoke))
        used |= {k for k in counts if k == spec.system or k.startswith(f"{spec.system}/")}
    if set(counts)-used:
        raise ValueError(f"{TRAIN_COUNTS_ENV}: {sorted(set(counts)-used)} name no dataset of this run "
                         f"({', '.join(s.system for s in specs)})")
    if _MIXTURE is not None:
        _MIXTURE = Mixture(_MIXTURE.name, tuple(out))
    _ACTIVE = out[0]


def apply_train_counts(counts: dict) -> None:
    """训练编号覆盖（不带冒烟档）；见 apply_startup_splits。"""
    apply_startup_splits(counts, None)


def train_counts() -> dict:
    """当前进程的每场景训练条数（启动时读的 PO_JEPA_SCENE_TRAIN_COUNTS）；没写时 {}。"""
    return dict(_TRAIN_COUNTS)


_TRAIN_COUNTS = parse_train_counts(os.environ.get(TRAIN_COUNTS_ENV))
SMOKE_EVAL_ENV = "PO_JEPA_SMOKE_EVAL_COUNT"


def smoke_eval_count() -> int | None:
    """P2 冒烟档：每个数据集的验证段、测试段只取开头几条；正式运行是 None。"""
    return _SMOKE_EVAL


def _parse_smoke(text):
    if not text:
        return None
    if not text.isdigit() or not 1 <= int(text) <= 200:
        raise ValueError(f"{SMOKE_EVAL_ENV} must be an integer 1…200, got {text!r}")
    return int(text)


_SMOKE_EVAL = _parse_smoke(os.environ.get(SMOKE_EVAL_ENV))


def apply_smoke_eval(count: int) -> None:
    """启动时给 active() 和混合数据的各数据集装上冒烟档（验证、测试各取开头 count 条）。"""
    global _ACTIVE, _MIXTURE
    from dataclasses import replace
    if _MIXTURE is not None:
        _MIXTURE = Mixture(_MIXTURE.name, tuple(replace(c, eval_count=count) for c in _MIXTURE.components))
        _ACTIVE = _MIXTURE.components[0]
    else:
        _ACTIVE = replace(_ACTIVE, eval_count=count)
if _MIXTURE is not None and _MIXTURE.components[0] != _ACTIVE:
    raise ValueError(f"{MIXTURE_ENV}={_MIXTURE.name}: {ENV} must name the mixture's first dataset {_MIXTURE.components[0].tag} "
                     f"(got {_ACTIVE.tag})")


def mixture() -> Mixture | None:
    """当前进程的混合数据；没开时 None。只在启动时从环境变量读取一次。"""
    return _MIXTURE


def _set_mixture_for_tests(value: Mixture | None) -> Mixture | None:
    global _MIXTURE
    old, _MIXTURE = _MIXTURE, value
    return old


@contextmanager
def scoped(spec: DatasetSpec):
    """CTX 混合数据：在这个 with 块里 active() 是 spec（读这个数据集的窗口、划分、控制随机流），退出时换回原值（异常也换回）。
    只在混合数据打开时用；spec 必须是混合数据里的一个。"""
    global _ACTIVE, _SCOPE_DEPTH
    if _MIXTURE is None or spec not in _MIXTURE.components:
        raise ValueError("scoped() is only for the datasets of the active mixture")
    old, _ACTIVE = _ACTIVE, spec
    _SCOPE_DEPTH += 1
    try:
        yield spec
    finally:
        _ACTIVE = old
        _SCOPE_DEPTH -= 1


_SCOPE_DEPTH = 0


def in_scope() -> bool:
    """CTX1-fix1：当前在 scoped() 块里（混合数据下按某一个数据集读缓存）。"""
    return _SCOPE_DEPTH > 0


START_TICKS = (0, 5, 10, 15, 20)
# CTX32（2026-12-16，Jerry 16:21 UTC 卡“新数据集看 8 秒，主场景不动”；规格书 v1.2 §17；docs/segments/CTX32.md）：登记上下文数据集。
#   规律审计系统（LAW_SYSTEMS）的 horizon=64 数据集：轨迹 64 tick（65 个特征步，tick 0…64），每个窗口的起点 t0 前有完整的
#   32 tick 上下文（特征步 z_{t0−32}…z_{t0} 共 33 步，下达动作 u_{t0−32}…u_{t0−1}），预测 T ∈ {1,2,4,8}，t0 + T ≤ 64。
#   起点：训练在 [32, 56] 的整数上均匀抽；验证每条轨迹用它自己的两个登记起点（REGISTERED_START_TICKS 里按编号轮换）；
#   测试见下面第二阶段的说明（全部合法起点）。
#   起点范围由数据集决定，不看模型开关：读不读上下文的臂用同一批窗口。别的数据集（含 horizon=64 的长时程测试集）照旧 0…20。
#   CTX32 第二阶段（2026-12-17，预登记 v2.0 §12.2、合并方案 §5/§7、数据集 v1.3 §3.3）：v1.3 的双井、单摆（调节项 schedule=v13、
#   horizon=64）也是登记上下文数据集。测试窗口改成“每条测试轨迹在每个时长的全部合法起点上都出题”：T ≤ 8 用全部五个起点，
#   T = 16 用 {32, 38, 44}，T = 32 只用 32（= 起点 + T ≤ 64，legal_starts）。验证仍是每条两个登记起点（registered_start_ticks）。
#   和 physlaw.schedule 的 STARTS、CONTEXT、HORIZON、LEGAL_STARTS 是同一张表（测试核）。
REGISTERED_CONTEXT_TICKS = 32
REGISTERED_CONTEXT_HORIZON = 64
REGISTERED_START_TICKS = (32, 38, 44, 50, 56)
REGISTERED_DURATIONS = (1, 2, 4, 8, 16, 32)          # 登记上下文数据集上出题的时长（主格子 8、16；32 只描述）
REGISTERED_LEGAL_STARTS = {t: tuple(s for s in REGISTERED_START_TICKS if s+t <= REGISTERED_CONTEXT_HORIZON)
                           for t in REGISTERED_DURATIONS}
SCHEDULE_KNOB = "schedule"                            # 数据集线程 DSET3 加在 variants 里的调节项名；缺省 = v6 日程，不写进串
REGISTERED_SCHEDULE = "v13"
REGISTERED_MAIN_SYSTEMS = ("double_well", "pendulum")
# P2（2026-12-20）：v1.4 的主场景（V14-integ-dyn，schedule=v14，horizon 64，上下文 32、起点 32–56，和 spec=4 同一时间协议）
# 也是登记上下文数据集：双井、单摆、弹球（弹球只有 v1.4 写法登记，v1.3 照旧不登记）
REGISTERED_SCHEDULE_V14 = "v14"
REGISTERED_MAIN_SYSTEMS_V14 = ("double_well", "pendulum", "bouncing_balls")


def registered_context(spec: "DatasetSpec | None" = None) -> bool:
    """CTX32：spec（默认当前数据集）是不是登记上下文数据集：规律审计系统的 horizon=64 数据集，或 v1.3 日程
    （schedule=v13）的 horizon=64 双井、单摆，或（P2）v1.4 日程（schedule=v14）的 horizon=64 双井、单摆、弹球。
    旧日程的 horizon=64 主场景（长时程测试集）不是。"""
    spec = active() if spec is None else spec
    if spec.system in LAW_SYSTEMS:
        return spec.knobs.horizon == REGISTERED_CONTEXT_HORIZON
    if spec.knobs.horizon != REGISTERED_CONTEXT_HORIZON:
        return False
    schedule = getattr(spec.knobs, SCHEDULE_KNOB, None)
    return ((spec.system in REGISTERED_MAIN_SYSTEMS and schedule == REGISTERED_SCHEDULE)
            or (spec.system in REGISTERED_MAIN_SYSTEMS_V14 and schedule == REGISTERED_SCHEDULE_V14))


def v14_registered(spec: "DatasetSpec") -> bool:
    """P2：v1.4 的登记数据集（规律审计系统 spec=4，或主场景 schedule=v14）。"""
    from .physlaw import core as _law
    if spec.system in LAW_SYSTEMS:
        return spec.knobs.spec == _law.V14_SPEC
    return getattr(spec.knobs, SCHEDULE_KNOB, None) == REGISTERED_SCHEDULE_V14


def legal_starts(duration_cycles, spec: "DatasetSpec | None" = None) -> tuple[int, ...]:
    """登记上下文数据集上时长 T 的合法起点（REGISTERED_LEGAL_STARTS）；T 不在 REGISTERED_DURATIONS 里报错。"""
    spec = active() if spec is None else spec
    if not registered_context(spec):
        raise ValueError(f"{spec.tag} is not a registered-context dataset")
    if type(duration_cycles) not in (int, float) or duration_cycles not in REGISTERED_DURATIONS:
        raise ValueError(f"duration must be one of {REGISTERED_DURATIONS} ticks")
    return REGISTERED_LEGAL_STARTS[int(duration_cycles)]


def start_tick_bounds(spec: "DatasetSpec | None" = None) -> tuple[int, int]:
    """窗口起点的闭区间：登记上下文数据集 [32, 56]，其余 [0, 20]（和以前相同）。"""
    return (REGISTERED_START_TICKS[0], REGISTERED_START_TICKS[-1]) if registered_context(spec) else (START_TICKS[0], START_TICKS[-1])


# CTX32 × DSET2（规格书 v1.2 §3.8、§3.2 I6e，2026-12-16）：M3 的初值是用这条轨迹自己的动作倒推的，瞄准的第一次接触之前的状态能预测
# 之后要下达的动作；预测起点早于这个时刻的窗口所有臂都不用（训练、验证、测试）。M1、M2 不筛。
EARLIEST_START_SYSTEMS = ("unequal_collisions",)
_EARLIEST = {}


def earliest_start(trajectory_id: int, spec: "DatasetSpec | None" = None) -> int:
    """登记上下文数据集里编号 trajectory_id 最早可用的预测起点：M3 是 physlaw 的 earliest_usable_start（只由编号、形状和流 0
    决定，不读系数；不早于 32），M1、M2 是 32。每个 (数据集, 编号) 只算一次。可用起点一个都没有时报错。"""
    spec = active() if spec is None else spec
    if not registered_context(spec):
        raise ValueError(f"{spec.tag} is not a registered-context dataset")
    if type(trajectory_id) is not int or trajectory_id < 0:
        raise ValueError("trajectory_id must be a non-negative int")
    first, last = start_tick_bounds(spec)
    if spec.system not in EARLIEST_START_SYSTEMS:
        return first
    key = (spec.tag, trajectory_id)
    if key not in _EARLIEST:
        from .physlaw import core
        if v14_registered(spec):
            # P2：v1.4（spec=4）的 M3 是 v1.3 式瞄准（只读前缀动作 u[0:t_aim]，t_aim ≤ 32，collisions._draw_geometry_v13），
            # 要用 v1.4 的模型（physlaw.v14_dataset.model）；core.model 是 v1.2 的瞄准，会把 32 以后的起点误删。生成后验收重抽的
            # 尝试换流 0、1，t_aim 照样 ≤ 32（schedule.prefix_split），所以按第 0 次算出的值总是 32
            from .physlaw import v14_dataset
            value = max(first, int(v14_dataset.model(spec.system).earliest_usable_start(trajectory_id, spec.knobs.shape)))
        else:
            value = max(first, int(core.model(spec.system).earliest_usable_start(trajectory_id, spec.knobs.shape)))
        if value > last:
            raise ValueError(f"{spec.tag} id {trajectory_id}: no usable prediction start (earliest {value} > {last})")
        _EARLIEST[key] = value
    return _EARLIEST[key]


def usable_start_bounds(trajectory_id: int, spec: "DatasetSpec | None" = None) -> tuple[int, int]:
    """这条轨迹上预测起点的闭区间：登记上下文数据集 [earliest_start, 56]，其余 start_tick_bounds（[0, 20]，和以前相同）。"""
    first, last = start_tick_bounds(spec)
    return (earliest_start(trajectory_id, spec), last) if registered_context(spec) else (first, last)


def start_ticks(spec: "DatasetSpec | None" = None) -> tuple[int, ...]:
    """验证窗口的五个起点（也是测试登记起点的全集）：登记上下文数据集 REGISTERED_START_TICKS，其余 START_TICKS。"""
    return REGISTERED_START_TICKS if registered_context(spec) else START_TICKS


def registered_start_ticks(trajectory_id: int, spec: "DatasetSpec | None" = None) -> tuple[int, int]:
    """CTX32：登记上下文数据集里一条轨迹的两个登记起点：REGISTERED_START_TICKS[i % 5] 和 [(i + 2) % 5]（i = 编号），排好序。
    和 physlaw.time_index.registered_starts 同一个轮换（那边是 8 tick 上下文的起点表）。现在只给验证窗口用；测试窗口从第二阶段起
    用全部合法起点（test_start_ticks、exam_windows）。"""
    spec = active() if spec is None else spec
    if not registered_context(spec):
        raise ValueError(f"{spec.tag} is not a registered-context dataset")
    spec.check_id(trajectory_id)
    s = REGISTERED_START_TICKS
    return tuple(sorted((s[trajectory_id % 5], s[(trajectory_id+2) % 5])))


REGISTERED_VALIDATION_TRAJECTORIES = 50   # CTX32：每条 2 个登记起点 × 4 时长，50 条仍是 400 个验证窗口
VALIDATION_TRAJECTORIES = 20   # v6 是 20 条 × 5 起点 × 4 时长 = 400 窗口；v7 保持同样的验证成本


def validation_ids(spec: DatasetSpec | None = None) -> list[int]:
    """训练中选 checkpoint 用的验证轨迹：v6 是全部 20 条；更大数据集在验证段内等距取 20 条（固定、不看结果）。"""
    spec = active() if spec is None else spec
    ids = list(spec.split_range("validation"))
    count = REGISTERED_VALIDATION_TRAJECTORIES if registered_context(spec) else VALIDATION_TRAJECTORIES   # CTX32
    if len(ids) <= count:
        return ids
    step = len(ids)/count
    return [ids[int(i*step)] for i in range(count)]


def test_start_ticks(trajectory_id: int, spec: DatasetSpec | None = None) -> tuple[int, ...]:
    """测试起点：v6 默认数据每条 5 个起点；更大数据集每条 2 个、按编号轮换，五个起点总体上出现次数相同。"""
    spec = active() if spec is None else spec
    if spec.split_for(trajectory_id) != "test":
        raise ValueError("test start ticks requested for a non-test trajectory")
    if registered_context(spec):
        # CTX32 第二阶段（预登记 v2.0 §12.2）：每条测试轨迹用全部五个登记起点（T ≤ 8 的合法起点；T = 16、32 的窗口由调用方用
        # legal_starts / exam_windows 再按终点筛）。M3 去掉早于最早可用起点的（规格书 v1.2 §3.8 I6e，所有臂一样）。
        first = earliest_start(trajectory_id, spec)
        return tuple(s for s in REGISTERED_START_TICKS if s >= first)
    if spec.system in LAW_SYSTEMS:
        # DSET1：规律审计系统的登记起点取 t₀ ∈ {8, 12, 16, 20, 24}（≥ K = 8，规格书 §3.8），每条 2 个、按编号轮换（同上）
        # DSET2（规格书 v1.2）：逐系统的口径见 time_index.PROTOCOLS（M3：64 tick、K = 32、起点 32…56）；数据集的 horizon 装不下
        # 登记窗口（t₀ + 8 > horizon）时直接报错
        from .physlaw import time_index
        law_spec = spec.knobs.spec        # V14-integ：spec=4（v1.4）用 v1.4 的窗口结构（time_index.V14_PROTOCOL），M1 也是
        ticks = time_index.registered_starts(spec.split_range("test").index(trajectory_id), spec.system, law_spec)
        ti = time_index.TimeIndex("pair", horizon=spec.knobs.horizon, K=time_index.context_length(spec.system, law_spec))
        for t0 in ticks:
            ti.assert_exam_start(t0)
            ti.check_window(t0, 8)
        return ticks
    if spec.test <= 20:
        return START_TICKS
    i = spec.split_range("test").index(trajectory_id)
    return tuple(sorted((START_TICKS[i % 5], START_TICKS[(i+2) % 5])))


def exam_windows(spec: "DatasetSpec | None" = None, durations=REGISTERED_DURATIONS) -> list[tuple[int, int, int]]:
    """登记上下文数据集的测试题目清单 [(轨迹号, 起点 s, 时长 T)]（预登记 v2.0 §12.2）：测试段每条轨迹 × 每个时长 T × 它在
    test_start_ticks 里、且在 legal_starts(T) 里的每个起点；按轨迹号、时长、起点升序。不读数据。"""
    spec = active() if spec is None else spec
    rows = []
    for tid in spec.split_range("test"):
        ticks = test_start_ticks(tid, spec)
        for t in durations:
            legal = legal_starts(t, spec)
            rows += [(tid, s, int(t)) for s in ticks if s in legal]
    return rows


def donor_id(trajectory_id: int, spec: DatasetSpec | None = None) -> int:
    """test 内下一条登记了相同测试起点的轨迹（循环）。

    v6 规模（test ≤ 20 条，每条 5 个起点）就是下一条轨迹；更大数据集每条只登记 2 个起点、按编号轮换
    （test_start_ticks），紧邻的下一条起点不同，delta_act 的 donor 窗口会被评测的登记检查拒绝，所以取下一条起点相同的
    （test 条数是 5 的倍数时就是编号 +5）。评测的 delta_act、state_readout 和 probe_actions 共用这一个映射
    （v7.1 机哥本机补丁 code-changes-v7.1-local-fixes.patch 第 1 处，原来只改在 evaluation.donor_id，这里改在源头）。
    """
    spec = active() if spec is None else spec
    r = spec.split_range("test")
    if trajectory_id not in r:
        raise ValueError("donor recipient must belong to test")
    ticks = test_start_ticks(trajectory_id, spec)
    i = r.index(trajectory_id)          # P2: by position (the multi-scene test ids are not contiguous)
    for k in range(1, len(r)):
        candidate = r[(i+k) % len(r)]
        if test_start_ticks(candidate, spec) == ticks:
            return candidate
    raise ValueError("no test donor shares the recipient's registered start ticks")


# P2: the smoke tier, the per-scene training counts and the multi-scene split table are applied last (they validate with
# v14_registered above); a multi-scene dataset without the table file fails here with a clear error
if _SMOKE_EVAL is not None or _TRAIN_COUNTS or any(multi_scene(c) for c in (_MIXTURE.components if _MIXTURE else (_ACTIVE,))):
    apply_startup_splits(_TRAIN_COUNTS, _SMOKE_EVAL)

"""v7：当前数据集（物理系统 + 轨迹条数 + 划分）的唯一来源。

v6 及以前把"200 条、160/20/20"写死在十几处；v7 把它们集中到这里。
默认值（未设置环境变量时）就是 v6 的双势阱 200 条，因此 v6 的缓存、测试和结果都不受影响。

run.py 用 --system / --trajectories 设置环境变量 PO_JEPA_DATASET="<system>:<count>"，
子进程启动时读取一次；同一进程内不允许中途切换，避免一半代码用旧划分。
"""
from dataclasses import dataclass
import os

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
        if trajectory_id < self.count:
            return True
        return start_tick+min(duration_ticks, BRANCH_SHORTEST_FUTURE) > self.branch_first_diff(trajectory_id)

    def trajectory_ids(self) -> list:
        """全部轨迹编号（升序）：0…count−1，带 pairs 时再加分支编号。编码、汇总按它列轨迹。"""
        return list(range(self.count))+list(self.branch_ids)

    @property
    def base_train(self) -> int:
        """编号 0…count−1 里训练段的条数（不含分支）。"""
        if self.base is not None:
            return self.count-self.validation-self.test
        return self.count*8//10

    @property
    def train(self) -> int:
        """训练段条数；TT8：带 pairs 时含分支。"""
        return self.base_train+len(self.branch_ids)

    @property
    def validation(self) -> int:
        if self.base is not None:
            return self.base.validation
        return self.count//10

    @property
    def test(self) -> int:
        if self.base is not None:
            return self.base.test
        return self.count-self.base_train-self.validation

    def split_range(self, split: str) -> range | IdRanges:
        """train/validation/test 对应的编号：普通数据集是连续区间；扩训练集的训练段是基础训练段加 base_count 以后的全部编号
        （IdRanges），验证段、测试段就是基础数据集的那两段。"""
        if self.base is not None:
            if split == "train":
                return IdRanges(self.base.split_range("train"), range(self.base.count, self.count))
            return self.base.split_range(split)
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
        if type(trajectory_id) is not int:
            raise ValueError(f"trajectory_id must be an integer in [0,{self.count-1}]")
        if 0 <= trajectory_id < self.count:
            return
        if self.paired and trajectory_id in self._branch_set():
            return                            # TT8：本数据集训练段的成对样本分支
        raise ValueError(f"trajectory_id must be an integer in [0,{self.count-1}]"
                         + (" or a branch id of this dataset" if self.paired else ""))

    @property
    def is_v6_default(self) -> bool:
        """v6 原始数据（双势阱 200 条）：沿用 v6 的缓存格式和来源核验。"""
        return self.system == DEFAULT_SYSTEM and self.count == DEFAULT_COUNT and not self.variant

    @property
    def scene(self) -> str:
        """场景名（系统 + 调节项），不含条数。"""
        return self.system if not self.variant else f"{self.system}~{self.variant}"

    @property
    def tag(self) -> str:
        return f"{self.scene}-{self.count}"


def parse(value: str | None) -> DatasetSpec:
    if not value:
        return DatasetSpec(DEFAULT_SYSTEM, DEFAULT_COUNT)
    scene, sep, count = value.rpartition(":")
    if not sep or not count.isdigit():
        raise ValueError(f"{ENV} must look like 'double_well:2000' or 'double_well~gain=2:2000', got {value!r}")
    system, _, knobs = scene.partition("~")
    from . import variants
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}; registered: {SYSTEMS}")
    return DatasetSpec(system, int(count), variants.format(system, variants.parse(system, knobs)))


_ACTIVE = parse(os.environ.get(ENV))


def active() -> DatasetSpec:
    """当前进程的数据集；只在启动时从环境变量读取一次。"""
    return _ACTIVE


def _set_for_tests(spec: DatasetSpec) -> DatasetSpec:
    """仅供测试切换；返回旧值以便恢复。正式入口只用环境变量。"""
    global _ACTIVE
    old, _ACTIVE = _ACTIVE, spec
    return old


START_TICKS = (0, 5, 10, 15, 20)
VALIDATION_TRAJECTORIES = 20   # v6 是 20 条 × 5 起点 × 4 时长 = 400 窗口；v7 保持同样的验证成本


def validation_ids(spec: DatasetSpec | None = None) -> list[int]:
    """训练中选 checkpoint 用的验证轨迹：v6 是全部 20 条；更大数据集在验证段内等距取 20 条（固定、不看结果）。"""
    spec = active() if spec is None else spec
    ids = list(spec.split_range("validation"))
    if len(ids) <= VALIDATION_TRAJECTORIES:
        return ids
    step = len(ids)/VALIDATION_TRAJECTORIES
    return [ids[int(i*step)] for i in range(VALIDATION_TRAJECTORIES)]


def test_start_ticks(trajectory_id: int, spec: DatasetSpec | None = None) -> tuple[int, ...]:
    """测试起点：v6 默认数据每条 5 个起点；更大数据集每条 2 个、按编号轮换，五个起点总体上出现次数相同。"""
    spec = active() if spec is None else spec
    if spec.split_for(trajectory_id) != "test":
        raise ValueError("test start ticks requested for a non-test trajectory")
    if spec.system in LAW_SYSTEMS:
        # DSET1：规律审计系统的登记起点取 t₀ ∈ {8, 12, 16, 20, 24}（≥ K = 8，规格书 §3.8），每条 2 个、按编号轮换（同上）
        # DSET2（规格书 v1.2）：逐系统的口径见 time_index.PROTOCOLS（M3：64 tick、K = 32、起点 32…56）；数据集的 horizon 装不下
        # 登记窗口（t₀ + 8 > horizon）时直接报错
        from .physlaw import time_index
        law_spec = spec.knobs.spec        # V14-integ：spec=4（v1.4）用 v1.4 的窗口结构（time_index.V14_PROTOCOL），M1 也是
        ticks = time_index.registered_starts(trajectory_id-spec.split_range("test").start, spec.system, law_spec)
        ti = time_index.TimeIndex("pair", horizon=spec.knobs.horizon, K=time_index.context_length(spec.system, law_spec))
        for t0 in ticks:
            ti.assert_exam_start(t0)
            ti.check_window(t0, 8)
        return ticks
    if spec.test <= 20:
        return START_TICKS
    i = trajectory_id-spec.split_range("test").start
    return tuple(sorted((START_TICKS[i % 5], START_TICKS[(i+2) % 5])))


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
    for k in range(1, len(r)):
        candidate = r.start+(trajectory_id-r.start+k) % len(r)
        if test_start_ticks(candidate, spec) == ticks:
            return candidate
    raise ValueError("no test donor shares the recipient's registered start ticks")

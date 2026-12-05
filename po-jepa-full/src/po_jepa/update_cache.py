"""SPEED（AUDIT1 #19，2026-12-05）：一次参数更新之内，只依赖参数的分解只算一次、复用。

一次训练更新要做 1 + Σ_{这批抽到的不同 k} 2^k + 2 次完整 Φ（时间一致性 + 空间一致性 2；二等分 5 次，多段切分 k ∈ {1,2,3} 时 5～17 次）。参数在 backward 和 optimizer.step 之前不变，
所以下面几样只依赖参数的量在同一次更新的每次 Φ 里都相同，却在每次 Φ 里重算：
  - 互逆读入读出的薄 QR（model.inverse_projection_weights；每次 Φ 3 次：project_in 的 W_in、projection_weights、画图部分的 U）；
  - BE 上限的最大奇异向量（dynamics.bounded_weights；GPU 上要把参数搬到 CPU 做 float64 SVD，每次都同步）；
  - 谱范数上限的最大奇异向量（dynamics.stabilized_weights，spectral_cap > 0 时）。

只在 runtime.training.train_step 的前向里打开（with parameter_maps_once()）；其余地方（评测、标定的梯度范数、诊断工具）
不开，行为和以前逐位相同。打开时：
  - 前向数值和不开时逐位相同（同一个确定的分解、同样的后续运算）；
  - 梯度在数学上相同；同一个分解结果被几次 Φ 共用，autograd 先把几路梯度加起来再往回传，加法顺序和不开时不同，
    所以只在浮点舍入内相同（tests/test_speed_update_cache.py 核）；
  - 键里带参数的 _version：optimizer.step、load_state_dict 之类的原地改动会让旧值失效，不会跨更新用到旧参数；
    键里还带 torch.is_grad_enabled()，no_grad 下算出的值不会被要梯度的前向拿去用。
不保存任何状态到检查点，不耗随机数。
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

_ACTIVE: dict | None = None
# 测试用：每个名字实际算了几次（只在打开时计数）
COMPUTED: dict = {}


@contextmanager
def parameter_maps_once():
    """在这个范围内，reuse() 对同一组参数（版本号不变）只算一次。不能嵌套。"""
    global _ACTIVE
    if _ACTIVE is not None:
        raise RuntimeError("parameter_maps_once cannot be nested")
    _ACTIVE = {}
    try:
        yield
    finally:
        _ACTIVE = None


def active() -> bool:
    return _ACTIVE is not None


def reuse(name: str, tensors: tuple, compute):
    """不在范围内时直接 compute()。在范围内时，按 (name, 各张量的身份和 _version, 是否要梯度) 复用上一次的结果。

    tensors 是这个量依赖的全部参数（None 跳过）；结果里引用的张量在范围结束后由调用者的计算图持有。"""
    if _ACTIVE is None:
        return compute()
    present = tuple(t for t in tensors if t is not None)
    key = (name, tuple(None if t is None else id(t) for t in tensors), torch.is_grad_enabled())
    stamp = tuple(t._version for t in present)
    hit = _ACTIVE.get(key)
    # hit[0] 持有张量本身，id 在范围内不会被别的张量复用
    if hit is not None and hit[1] == stamp:
        return hit[2]
    value = compute()
    COMPUTED[name] = COMPUTED.get(name, 0)+1
    _ACTIVE[key] = (present, stamp, value)
    return value

"""METHOD 开关一：动力学状态的无标签粗尺度损失（2026-12-05，进步空间分析 §4 第 7 项；Jerry 18:59 UTC 定的公平比较标准下
属于方法本身，默认关）。

依据是原型实验（`2026-12-02_direct-prediction-gap-localization.md` §11.4 C 行、`unified-plan/2026-12-03_global-state-action-pathway-design.md`
§4）：只靠特征预测损失，状态学不准、动作学不进去；给状态加一个“去预测冻结特征的固定粗码”的损失，位置误差 12.9 → 5.2 像素、
去掉动作变 15.3 像素。这里把它搬到正式结构的潜在状态场 Y [B,N,d] 上：

  粗码（固定，不训练、不用物理标签）：c(Z) = diag(1/s)·Vᵀ(pool(LN(Z)) − μ) ∈ R^{G²×k}
    LN 是和 JEPA 目标同一个逐 token LayerNorm（无 affine，eps 1e-5）；pool 把 H×W 网格平均到 G×G 个区块（adaptive_avg_pool2d，
    token 按行优先排列，和 geometry.GridSpec 一致）；μ、V（E×k，主成分）、s（主成分标准差）在训练段的真实特征上拟合一次，
    所有区块共用同一组（fit_coarse_code），存成 configs/coarse/<标定标签>.json，训练和评测都读同一个文件。
  头（可训练，逐区块共用）：h(y) = W y + b，W ∈ R^{k×d}，参数 d·k + k（d = 64 时 520 个，计入容量）。
  损失：L_c = mean|h(pool(Y_T)) − c(Z_{t+T})| + mean|h(pool(Y_0)) − c(Z_t)|，均值取遍 batch、区块和 k。
    Y_T、Y_0 是时间一致性支路里那次直接预测（也是 JEPA 项用的那一次）的终点和起点状态场，不另做前向；c 停梯度（来自冻结特征）。
  总目标多一项 λ_g·L_c（不乘一致性预热 w(s)：它和 JEPA 项一样是预测损失）。

不会塌缩：粗码是冻结编码器输出的确定函数，不随模型变。读入 W_in 的尺度 S 可学，但 h 也可学，两者一起只决定“状态里有没有
粗码的信息”，没有让损失平凡变小的方向。和画图部分的关系：画图部分不进 L_c（它读 Y 但不产生 Y），所以 L_c 只经动力学和读入
起作用，归因上仍是“动作只经物理算子进来”。

G、k 的取值：G = 4（16×16 网格上每区块 4×4 个 token，和原型的 4×4 池化相同），k = 8（原型全局码取 8 维，前 8 个主成分解释
平均特征方差 93%）。都是固定常数，不进开关。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional

COARSE_CELLS = 4            # G：每边的区块数
COARSE_DIMS = 8             # k：每个区块的码维数
COARSE_SCHEMA = "coarse_code_v1"
COARSE_LN_EPS = 1e-5        # 和 JEPA 目标的 LayerNorm 相同
COARSE_TICKS = (0, 10, 20)  # 拟合用的帧：训练段每条轨迹的第 0、10、20 帧（WindowQuery 的起点范围是 0–20）


def pool_cells(field: Tensor, height: int, width: int, cells: int = COARSE_CELLS) -> Tensor:
    """[B,N,C]（N = H·W，行优先）→ [B,G²,C]，每个区块取 token 平均（adaptive_avg_pool2d，网格不整除时区块大小差 1）。"""
    if field.ndim != 3 or field.shape[1] != height*width:
        raise ValueError("field must be [B, H*W, C] in row-major token order")
    if height < cells or width < cells:
        raise ValueError(f"the grid {height}x{width} is smaller than the {cells}x{cells} coarse cells")
    b, _, c = field.shape
    grid = field.transpose(1, 2).reshape(b, c, height, width)
    return functional.adaptive_avg_pool2d(grid, cells).reshape(b, c, cells*cells).transpose(1, 2)


def layer_norm_tokens(raw: Tensor) -> Tensor:
    """和 losses.jepa_distance 的目标同一个 LN（沿 E，无 affine）。"""
    return functional.layer_norm(raw, (raw.shape[-1],), eps=COARSE_LN_EPS)


def coarse_code(raw: Tensor, height: int, width: int, mean: Tensor, basis: Tensor, scale: Tensor) -> Tensor:
    """冻结特征 [B,N,E] → 粗码 [B,G²,k]（停梯度，模型精度）。mean [E]、basis [E,k]、scale [k] 是拟合好的固定量。"""
    pooled = pool_cells(layer_norm_tokens(raw.detach()), height, width)
    return ((pooled-mean)@basis)/scale


def fit_coarse_code(frames, height: int, width: int, *, dims: int = COARSE_DIMS) -> dict:
    """在一串冻结特征帧（每个 [N,E] 或 [B,N,E]，任意设备）上拟合 μ、V、s：所有帧、所有区块的区块平均特征共用一组主成分。

    float64 累加一阶、二阶矩，eigh 取最大的 dims 个；V 的每列按“绝对值最大的分量为正”定号（结果只取决于数据，不取决于
    eigh 的符号约定）。返回普通 Python 数（写 JSON 用）。"""
    first, second, count = None, None, 0
    for frame in frames:
        frame = frame if frame.ndim == 3 else frame[None]
        cells = pool_cells(layer_norm_tokens(frame.detach().to(dtype=torch.float64, device="cpu")), height, width)
        cells = cells.reshape(-1, cells.shape[-1])
        if first is None:
            first = torch.zeros(cells.shape[1], dtype=torch.float64)
            second = torch.zeros(cells.shape[1], cells.shape[1], dtype=torch.float64)
        first += cells.sum(0)
        second += cells.transpose(0, 1)@cells
        count += cells.shape[0]
    if count < 2*dims:
        raise ValueError(f"need at least {2*dims} cell samples to fit the coarse code (got {count})")
    mean = first/count
    covariance = (second-count*torch.outer(mean, mean))/(count-1)
    covariance = (covariance+covariance.transpose(0, 1))/2
    values, vectors = torch.linalg.eigh(covariance)
    values, vectors = values.flip(0)[:dims], vectors.flip(1)[:, :dims]
    if not bool((values > 0).all()):
        raise ValueError("the leading coarse-code variances must be positive")
    sign = torch.sign(vectors.gather(0, vectors.abs().argmax(0, keepdim=True)))
    vectors = vectors*sign
    total = float(torch.diagonal(covariance).sum())
    return dict(schema=COARSE_SCHEMA, cells=COARSE_CELLS, dims=dims, samples=count, mean=mean.tolist(),
                basis=vectors.tolist(), scale=values.sqrt().tolist(),
                explained_variance_ratio=(values/total).tolist())


def read_coarse_code(path: Path, data: bytes | None = None) -> dict:
    """读拟合好的粗码文件并核格式；返回 float32 CPU 张量 mean [E]、basis [E,k]、scale [k] 和 cells、dims。
    data：调用者已读到的文件字节（训练用 checks.read_calibration_bytes 读，登记的摘要就是解析的这份字节）。"""
    path = Path(path)
    if data is None and not path.is_file():
        raise ValueError(f"粗码文件 {path} 不存在：先在同一数据集上跑 python tools/fit_coarse_code.py --system <场景> "
                         "--trajectories <条数> --features-root <特征目录>（在训练段真实特征上拟合一次，CPU 几分钟）")
    record = json.loads((path.read_bytes() if data is None else data).decode("utf-8"))
    if (record.get("schema") != COARSE_SCHEMA or record.get("cells") != COARSE_CELLS or record.get("dims") != COARSE_DIMS):
        raise ValueError(f"{path} is not a {COARSE_SCHEMA} file with {COARSE_CELLS}x{COARSE_CELLS} cells and {COARSE_DIMS} dims")
    mean = torch.tensor(record["mean"], dtype=torch.float64)
    basis = torch.tensor(record["basis"], dtype=torch.float64)
    scale = torch.tensor(record["scale"], dtype=torch.float64)
    if mean.ndim != 1 or basis.shape != (mean.shape[0], COARSE_DIMS) or scale.shape != (COARSE_DIMS,):
        raise ValueError(f"{path}: mean/basis/scale have inconsistent shapes")
    if not all(bool(torch.isfinite(t).all()) for t in (mean, basis, scale)):
        raise ValueError(f"{path}: mean/basis/scale have nonfinite values")
    if not bool((scale > 0).all()):
        raise ValueError(f"{path}: scale has nonpositive values")
    return dict(mean=mean.float(), basis=basis.float(), scale=scale.float(), cells=COARSE_CELLS, dims=COARSE_DIMS)


def coarse_state_loss(model, start: Tensor, end: Tensor, raw_z: Tensor, raw_target: Tensor, height: int, width: int) -> Tensor:
    """L_c = mean|h(pool(Y_T)) − c(Z*)| + mean|h(pool(Y_0)) − c(Z)|（模块说明）。start/end = Y_0/Y_T [B,N,d]，返回零维 float32。"""
    head = model.coarse_head
    buffers = (model.coarse_mean, model.coarse_basis, model.coarse_scale)
    terms = []
    for state, raw in ((end, raw_target), (start, raw_z)):
        prediction = head(pool_cells(state, height, width))
        target = coarse_code(raw, height, width, *buffers)
        terms.append((prediction-target).abs().mean())
    loss = terms[0]+terms[1]
    if loss.dtype != torch.float32 or not bool(torch.isfinite(loss)):
        raise ValueError("coarse state loss must be a finite float32 scalar")
    return loss


def coarse_head_parameters(dynamic_dim: int) -> int:
    """头的参数数 d·k + k（文档、测试用）。"""
    return dynamic_dim*COARSE_DIMS+COARSE_DIMS

"""ENC21：冻结 V-JEPA 2.1 ViT-g/16 编码器的构造与加载（docs/segments/ENC21.md）。

和 po_jepa.vjepa（V-JEPA 2）并列，不改那边任何一行：
- 源码：同一个上游提交 vjepa.UPSTREAM_COMMIT（204698b，这个提交里已有 app/vjepa_2_1），导入
  app.vjepa_2_1.models.vision_transformer（它再导入 src.masks.utils、src.utils.tensors），显式绑定上游根，不改 sys.path、
  不调 torch.hub、不联网；进程里有别处来的同名 src / app 包就拒绝。
- 架构：官方 hub（src/hub/backbones.py 的 _make_vjepa2_1_model + vjepa2_1_vit_giant_384）的构建参数，原样照抄：
  vit_giant_xformers（宽 1408、40 层、22 头），img_size=(384, 384)，num_frames=64，tubelet_size=2，use_sdpa，
  uniform_power=False，use_rope=True，img_temporal_dim_size=1，interpolate_rope=True，modality_embedding 默认开。
  hub 写的是 use_SiLU=False、wide_SiLU=True（大写，被 **kwargs 吞掉），实际生效的是同名小写参数的默认值 False、True；
  这里直接写小写参数、取同样的值，构造出的模型完全相同。
- 输入 256×256：token 网格 16×16。RoPE 插值把位置缩放到预训练网格 256/16 = 16 格，16 格输入时系数 (16−1)/(16−1) = 1，
  位置与不插值相同。原生分辨率（native_encoder，R = 192/320/384）时位置被缩放到同一范围（这是官方 2.1 的行为，
  V-JEPA 2 是整数位置不缩放），见 ENC21.md §3。
- 视频路径：送 [B,3,2,H,W]（两帧 tubelet；单帧复制或 tubelet=pair 两帧），时间维 2 ≠ img_temporal_dim_size=1，
  走 patch_embed（Conv3d，tubelet 2）+ video_mod_embed，和 V-JEPA 2 的“单帧复制两份凑 tubelet”是同一种喂法。
  不用官方的单帧图像路径（[B,3,1,H,W]，patch_embed_img + img_mod_embed）：编码口径沿用现有协议（Jerry 2026-12-16 定）。
- 输出：推理时（training=False、return_hierarchical=False）是最后一层过 norms_block[-1] 的 [B,256,1408]，就是缓存存的
  raw token；不取深层监督的四层拼接。
- 权重：发布文件 vjepa2_1_vitg_384.pt 整份的 SHA256 先核（encoders.REGISTRY["vjepa21"]），再只读其中的 target_encoder
  （read_entry：torch 的 weights_only 反序列化器读结构，张量数据只按需读 target_encoder 用到的记录；文件约 16.9 GB，
  整份 torch.load 要同样大的内存，mmap=True 在不允许超额分配的机器上也会失败，见 ENC21.md §3），前缀 module.、backbone.
  按顺序各清一次，严格加载（缺键、多键都报错）。读出的数值和整份 torch.load 逐位相同（ENC21 交接的真权重核对）。
"""
from dataclasses import dataclass
import importlib
import io
from importlib.machinery import ModuleSpec
import importlib.util
from pathlib import Path
import subprocess
import sys

import torch

from . import vjepa
from .encoders import identity

UPSTREAM_COMMIT = vjepa.UPSTREAM_COMMIT
CHECKPOINT_SHA = identity("vjepa21").checkpoint_sha256
PUBLICATION = identity("vjepa21").publication
CONFIG_SOURCE = "src/hub/backbones.py:_make_vjepa2_1_model+vjepa2_1_vit_giant_384"


@dataclass(frozen=True)
class Encoder21ArchitectureSpec:
    """V-JEPA 2.1 ViT-g/16 的固定构建参数（官方 hub）；construct_img_size 是构造参数，实际输入 256×256。"""

    upstream_commit: str
    config_source: str
    model_name: str
    construct_img_size: int
    patch_size: int
    tubelet_size: int
    num_frames: int
    use_rope: bool
    use_sdpa: bool
    use_silu: bool
    wide_silu: bool
    uniform_power: bool
    img_temporal_dim_size: int
    interpolate_rope: bool
    modality_embedding: bool
    use_activation_checkpointing: bool


def architecture() -> Encoder21ArchitectureSpec:
    """唯一允许的 2.1 架构（官方 hub 的 vjepa2_1_vit_giant_384）。"""
    return Encoder21ArchitectureSpec(UPSTREAM_COMMIT, CONFIG_SOURCE, "vit_giant_xformers", 384, 16, 2, 64,
                                     True, True, False, True, False, 1, True, True, False)


def checkpoint_spec(path: Path) -> vjepa.LocalCheckpointSpec:
    """2.1 发布权重的加载规则：整份文件 SHA、target_encoder、两种前缀、严格加载。"""
    return vjepa.LocalCheckpointSpec(Path(path), CHECKPOINT_SHA, PUBLICATION, "target_encoder",
                                     ("module.", "backbone."), True, (), ())


def _bind(name: str, root: Path) -> None:
    """把上游根下的 name 目录绑定成命名空间包 name（上游 src、app 都没有 __init__.py）；已绑定到同一处就复用。"""
    target = (root/name).resolve()
    module = sys.modules.get(name)
    if module is None:
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(target)]
        sys.modules[name] = importlib.util.module_from_spec(spec)
        return
    paths = list(getattr(module, "__path__", ()))
    if len(paths) != 1 or Path(paths[0]).resolve() != target:
        raise ImportError(f"{name} module has foreign origin: {paths}")


def _check_origins(root: Path) -> None:
    """进程里所有 src.* / app.* 模块都必须来自这个上游根（拒绝同名的外部包）。"""
    for name, module in tuple(sys.modules.items()):
        top = name.split(".", 1)[0]
        if top not in ("src", "app"):
            continue
        paths = ([module.__file__] if getattr(module, "__file__", None) else list(getattr(module, "__path__", ())))
        if not paths or any(not Path(p).resolve().is_relative_to(root/top) for p in paths):
            raise ImportError(f"{top} module has foreign origin: {name}: {paths}")


def _import_official_encoder21(upstream_root: Path, commit: str):
    """核本地上游提交，绑定 src、app 两个命名空间包，只导入 app.vjepa_2_1.models.vision_transformer。"""
    root = Path(upstream_root).resolve(strict=True)
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"upstream commit must be {UPSTREAM_COMMIT}, got {commit}")
    actual = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    if actual != commit:
        raise ValueError(f"upstream commit mismatch: expected {commit}, actual {actual}")
    _check_origins(root)
    _bind("src", root)
    _bind("app", root)
    official = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
    _check_origins(root)
    if Path(official.__file__).resolve() != root/"app"/"vjepa_2_1"/"models"/"vision_transformer.py":
        raise ImportError(f"unexpected encoder source: {official.__file__}")
    return official


def build_encoder_architecture(*, upstream_root: Path, architecture: Encoder21ArchitectureSpec,
                               initialization_seed: int) -> vjepa.ArchitectureBuild:
    """构造 CPU float32 的 2.1 ViT-g 架构（尚未加载权重）。临时 CPU RNG 和默认精度退出后恢复（同 vjepa 的做法）。"""
    expected = globals()["architecture"]()
    if architecture != expected:
        raise ValueError("architecture differs from the fixed V-JEPA 2.1 ViT-g hub specification")
    official = _import_official_encoder21(upstream_root, architecture.upstream_commit)
    previous_dtype = torch.get_default_dtype()
    try:
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(initialization_seed)
            torch.set_default_dtype(torch.float32)
            encoder = official.vit_giant_xformers(
                patch_size=architecture.patch_size,
                img_size=(architecture.construct_img_size, architecture.construct_img_size),
                num_frames=architecture.num_frames, tubelet_size=architecture.tubelet_size,
                use_sdpa=architecture.use_sdpa, use_silu=architecture.use_silu, wide_silu=architecture.wide_silu,
                uniform_power=architecture.uniform_power, use_rope=architecture.use_rope,
                img_temporal_dim_size=architecture.img_temporal_dim_size,
                interpolate_rope=architecture.interpolate_rope, modality_embedding=architecture.modality_embedding,
                use_activation_checkpointing=architecture.use_activation_checkpointing,
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    if (encoder.embed_dim, len(encoder.blocks), encoder.patch_size, encoder.tubelet_size, encoder.num_frames,
            encoder.img_height, encoder.img_width, encoder.img_temporal_dim_size, encoder.is_video,
            encoder.modality_embedding, encoder.use_rope) != (1408, 40, 16, 2, 64, 384, 384, 1, True, True, True):
        raise ValueError("official 2.1 encoder did not apply the requested architecture")
    if any(not blk.attn.interpolate_rope or blk.attn.pretrained_grid_size != 16 for blk in encoder.blocks):
        raise ValueError("2.1 RoPE must interpolate to the pretrained 16-patch grid")
    if any(t.device.type != "cpu" or (t.is_floating_point() and t.dtype != torch.float32)
           for t in (*encoder.parameters(), *encoder.buffers())):
        raise ValueError("encoder construction must produce CPU float32 parameters/buffers")
    return vjepa.ArchitectureBuild(encoder, architecture, initialization_seed, "random_architecture_only")


def read_entry(path: Path, key: str) -> dict:
    """只读 torch zip 检查点里的 checkpoint[key]（{名字: 张量} 的扁平字典），不把其余条目的张量数据读进内存。

    结构用 torch 的 weights_only 反序列化器（torch._weights_only_unpickler，和 torch.load(weights_only=True) 同一个，
    只允许张量、存储和基本容器）读出；每个存储先给一个同 dtype、同字节数的 meta 存储（不占内存），记下它对应的数据记录名。
    然后只对 checkpoint[key] 里的张量，按记录名读出那份存储的原字节，按存储偏移、形状、步长取出并复制成普通 CPU 张量。
    适用范围（ENC21-fix1，Codex ENC21-1b P3；不是 torch.load 的通用替代）：小端主机、小端保存（没有 byteorder 记录的旧文件
    按小端读）的检查点里，普通稠密（strided）、带类型存储、无共轭/取负标记的张量。在这个范围内每个张量的元素值、dtype、
    形状和 torch.load 相同（发布的 2.1 权重 494 个张量逐位核过，见 docs/segments/ENC21.md §5）；每个张量各自复制，
    不保留张量之间共享存储的关系。范围之外（稀疏、量化、共轭或取负视图、无类型存储上另指定 dtype 的张量、大端）一律报错，不猜。
    """
    from torch import _weights_only_unpickler
    if sys.byteorder != "little":
        raise RuntimeError("read_entry assumes a little-endian host (the published checkpoints are little-endian)")
    reader = torch._C.PyTorchFileReader(str(path))
    records = reader.get_all_records()
    pickles = [r for r in records if r == "data.pkl" or r.endswith("/data.pkl")]
    if len(pickles) != 1:
        raise ValueError(f"expected one data.pkl in {path}, found {pickles}")
    prefix = pickles[0][:-len("data.pkl")]
    if f"{prefix}byteorder" in records and reader.get_record(f"{prefix}byteorder").decode() != "little":
        raise ValueError("checkpoint was not saved little-endian")
    storages, origin = {}, {}

    def persistent_load(saved_id):
        if not isinstance(saved_id, tuple) or len(saved_id) != 5:
            raise ValueError(f"unexpected persistent id {saved_id!r}")
        typename, storage_type, name, _location, numel = saved_id
        if (typename.decode() if isinstance(typename, bytes) else typename) != "storage":
            raise ValueError(f"unexpected persistent type {typename!r}")
        name = name.decode() if isinstance(name, bytes) else name
        dtype = torch.uint8 if storage_type is torch.UntypedStorage else storage_type.dtype
        if name not in storages:
            meta = torch.UntypedStorage(numel*torch._utils._element_size(dtype), device="meta")
            storages[name] = torch.storage.TypedStorage(wrap_storage=meta, dtype=dtype, _internal=True)
            origin[meta._cdata] = (name, dtype, numel)
        return storages[name]

    unpickler = _weights_only_unpickler.Unpickler(io.BytesIO(reader.get_record(pickles[0])), encoding="utf-8")
    unpickler.persistent_load = persistent_load
    content = unpickler.load()
    if not isinstance(content, dict) or key not in content:
        raise KeyError(key)
    out = {}
    for name, meta in content[key].items():
        if not isinstance(meta, torch.Tensor) or meta.device.type != "meta":
            raise ValueError(f"{key}.{name} is not a stored tensor")
        if meta.layout != torch.strided or meta.is_quantized or meta.is_conj() or meta.is_neg():
            raise ValueError(f"{key}.{name}: only plain dense tensors are supported (no sparse, quantized, conj or neg views)")
        record, dtype, numel = origin[meta.untyped_storage()._cdata]
        if meta.dtype != dtype:
            raise ValueError(f"{key}.{name}: tensor dtype {meta.dtype} differs from its storage dtype {dtype}")
        flat = torch.frombuffer(bytearray(reader.get_record(f"{prefix}data/{record}")), dtype=dtype)
        if flat.numel() != numel:
            raise ValueError(f"{key}.{name}: storage {record} has {flat.numel()} elements, expected {numel}")
        out[name] = flat.as_strided(tuple(meta.shape), tuple(meta.stride()), meta.storage_offset()).clone()
    return out


def load_local_encoder(build: vjepa.ArchitectureBuild, *, checkpoint: vjepa.LocalCheckpointSpec) -> vjepa.LoadedEncoder:
    """严格核实并加载 2.1 发布权重的 target_encoder，返回同一个编码器对象和加载报告。

    规则和 vjepa.load_local_encoder 相同（先核整份文件 SHA，再 weights_only 读；前缀按顺序各清一次；先核全部 shape；
    缺键、多键必须等于事先允许的列表，这里都是空），只是用 read_entry 只读 target_encoder（16.9 GB 的文件不整份读进内存）。
    """
    if not isinstance(build.architecture, Encoder21ArchitectureSpec):
        raise TypeError("load_local_encoder (2.1) needs a build from vjepa21.build_encoder_architecture")
    if checkpoint != checkpoint_spec(checkpoint.path):
        raise ValueError("2.1 checkpoint rule differs from the fixed rule (SHA, publication, target_encoder, prefixes, strict)")
    path, sha256 = vjepa._checkpoint_identity(checkpoint)
    state = read_entry(path, checkpoint.encoder_key)
    cleaned = {}
    for key, value in state.items():
        for prefix in checkpoint.strip_prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in cleaned:
            raise ValueError(f"checkpoint prefix collision: {key}")
        cleaned[key] = value
    expected = build.encoder.state_dict()
    mismatches = [f"{key}: checkpoint {tuple(value.shape)}, model {tuple(expected[key].shape)}"
                  for key, value in cleaned.items() if key in expected and value.shape != expected[key].shape]
    if mismatches:
        raise RuntimeError("checkpoint shape mismatch: " + "; ".join(mismatches))
    missing = tuple(sorted(expected.keys() - cleaned.keys()))
    unexpected = tuple(sorted(cleaned.keys() - expected.keys()))
    if missing or unexpected:
        raise RuntimeError(f"checkpoint key mismatch: missing_keys={missing}, unexpected_keys={unexpected}")
    result = build.encoder.load_state_dict(cleaned, strict=True)
    del state, cleaned
    report = vjepa.CheckpointReport(path, sha256, checkpoint.encoder_key, tuple(sorted(result.missing_keys)),
                                    tuple(sorted(result.unexpected_keys)), True, build.architecture)
    return vjepa.LoadedEncoder(build.encoder, report)

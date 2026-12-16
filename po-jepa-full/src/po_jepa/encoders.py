"""ENC21：v7 数据集可选的冻结编码器登记表（数据集调节项 encoder，见 po_jepa.variants；docs/segments/ENC21.md）。

- vjepa2（默认）：冻结 V-JEPA 2 ViT-g/16（vjepa2-vitg-fpc64-256，上游 vjepa2@204698b 的 src/models），权重 SHA 就是
  runtime/cache.CHECKPOINT_SHA。构建、加载和以前逐字相同（load_frozen 的 vjepa2 分支就是 encode_v7 原来那几行）。
- vjepa21：冻结 V-JEPA 2.1 ViT-g/16（vjepa2_1_vitg_384.pt 的 target_encoder，同一上游提交的 app/vjepa_2_1，官方 hub
  的构建参数；po_jepa.vjepa21）。宽 1408、40 层；256×256 输入仍是 16×16 token（RoPE 插值），缓存形状 [帧,256,1408] 不变。

两者共用同一个上游提交（204698b 含 app/vjepa_2_1）、同一个固定 DROID 预处理（runtime/cache.preprocess_spec）、同一套
帧到 tubelet 的规则（一阶单帧复制、二阶 tubelet=pair 两帧），只换编码器本身。缓存读取按当前数据集的 encoder 调节项核
manifest 里的权重 SHA（checkpoint_sha256），所以 2.1 的特征不会被当成 V-JEPA 2 读进来，反过来也一样。

导入本模块不读文件、不导入 torch。
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EncoderIdentity:
    """一个冻结编码器的身份：调节项名、发布权重文件的 SHA256（整份文件）、发布地址、说明。"""
    name: str
    checkpoint_sha256: str
    publication: str
    description: str


REGISTRY = {
    # 和 runtime/cache.CHECKPOINT_SHA、cache.PUBLICATION 相同（test_enc21 核）；cache.py 里的常量仍是 V-JEPA 2 的（DROID 等只用它）
    "vjepa2": EncoderIdentity(
        "vjepa2", "67129f011434e605d894e69f2c8e13d9db118deabe59d54bf6e0fa62c2c5cb8e",
        "https://huggingface.co/facebook/vjepa2-vitg-fpc64-256/resolve/875c192b7b704b87d1e1d99345769632dd5f739a/original/model.pth",
        "frozen V-JEPA 2 ViT-g/16 256 (upstream src/models, A06 build)"),
    # 编码器确认（2026-12-16，预登记 unified-plan/encoder-v21 §5e）定的正式编码器；SHA 是发布文件整份的 SHA256
    # （研究脚本 README_run.md 的表，和确认阶段用的同一份）
    "vjepa21": EncoderIdentity(
        "vjepa21", "b417628f1618c8bd52c0f419800b802f65794288c6ef2ff85c1341a1ae587cba",
        "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt",
        "frozen V-JEPA 2.1 ViT-g/16 (upstream app/vjepa_2_1, official hub build, 256 input, target_encoder)"),
}
DEFAULT = "vjepa2"


def identity(name: str) -> EncoderIdentity:
    """调节项名 → 身份；没登记的名字直接报错（不回退到 V-JEPA 2）。"""
    if name not in REGISTRY:
        raise ValueError(f"unknown encoder {name!r}; registered: {tuple(REGISTRY)}")
    return REGISTRY[name]


def name_of(spec=None) -> str:
    """数据集（默认当前数据集）的编码器调节项。"""
    if spec is None:
        from . import datasets
        spec = datasets.active()
    return spec.knobs.encoder


def checkpoint_sha256(spec=None) -> str:
    """数据集（默认当前数据集）应有的编码器权重 SHA：缓存读取核 manifest 的 encoder_checkpoint_sha256 和加载报告用它。"""
    return identity(name_of(spec)).checkpoint_sha256


def generator_sources(name: str) -> tuple[str, ...]:
    """encode_v7 写进 manifest generator_source_sha256 的额外源码：V-JEPA 2 不加（旧 manifest 逐字不变），2.1 加这两个。"""
    identity(name)
    return () if name == DEFAULT else ("src/po_jepa/encoders.py", "src/po_jepa/vjepa21.py")


def load_frozen(name: str, *, upstream_root: Path, checkpoint: Path):
    """按调节项构建并加载冻结编码器 → vjepa.LoadedEncoder（再交给 FrozenFrameEncoder / FrozenClipEncoder / Native*Encoder）。

    vjepa2：与 tools/encode_v7.py 原来的构建、加载逐字相同（A06 架构、权重 SHA = cache.CHECKPOINT_SHA、严格加载）。
    vjepa21：po_jepa.vjepa21（同一上游提交的 app/vjepa_2_1、官方 hub 构建参数、权重 SHA = REGISTRY["vjepa21"]、严格加载）。
    """
    identity(name)
    if name == "vjepa2":
        from . import vjepa
        from .runtime import cache
        arch = vjepa.EncoderArchitectureSpec(vjepa.UPSTREAM_COMMIT, "configs/train/vitg16/droid-256px-8f.yaml",
            "vit_giant_xformers", 256, 16, 2, 512, True, True, False, True, True, True)
        build = vjepa.build_encoder_architecture(upstream_root=upstream_root, architecture=arch, initialization_seed=0)
        return vjepa.load_local_encoder(build, checkpoint=vjepa.LocalCheckpointSpec(
            checkpoint, cache.CHECKPOINT_SHA, cache.PUBLICATION, "target_encoder",
            ("module.", "backbone."), True, (), ()))
    from . import vjepa21
    build = vjepa21.build_encoder_architecture(upstream_root=upstream_root, architecture=vjepa21.architecture(),
                                               initialization_seed=0)
    return vjepa21.load_local_encoder(build, checkpoint=vjepa21.checkpoint_spec(checkpoint))


def frozen_encoder(loaded, *, device, pair: bool, resolution: int | None = None):
    """已加载的编码器 → 编码包装（和 encode_v7 写缓存用的是同一组类，两种编码器共用）：
    单帧复制 vjepa.FrozenFrameEncoder（encode_start / encode_target）、两帧 tubelet_probe.FrozenClipEncoder（encode_clip）；
    给 resolution 时是原生分辨率版 native_encoder.NativeFrameEncoder / NativeClipEncoder。输入是预处理后的 CPU float32
    [B,3,R,R]（R 默认 256，预处理 runtime/cache.preprocess_spec），输出 raw [B,(R/16)²,1408]。"""
    from . import vjepa
    from .runtime import cache
    kw = dict(preprocess=cache.preprocess_spec(), encoder_device=device, autocast_dtype=None)
    if resolution is not None:
        from . import native_encoder
        return (native_encoder.NativeClipEncoder if pair else native_encoder.NativeFrameEncoder)(loaded, resolution=resolution, **kw)
    if pair:
        from . import tubelet_probe
        return tubelet_probe.FrozenClipEncoder(loaded, **kw)
    return vjepa.FrozenFrameEncoder(loaded, **kw)


def load_report_record(loaded) -> dict:
    """写进 manifest generation.encoder_load_report 的加载报告（和 encode_v7 原来的字段相同）。"""
    r = loaded.report
    return dict(path=str(r.path), sha256=r.sha256, encoder_key=r.encoder_key, strict=r.strict,
                missing_keys=list(r.missing_keys), unexpected_keys=list(r.unexpected_keys),
                architecture=dict(vars(r.architecture)))

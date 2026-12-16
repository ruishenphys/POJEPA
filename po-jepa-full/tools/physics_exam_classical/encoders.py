"""Encoders for the physics-exam validation (prototype; same construction as unified-plan/physics-exam/scripts/encoders.py,
which follows unified-plan/encoder-v21/scripts/enc_encode.py).
dinov2s: DINOv2 ViT-S/14, 256->224 bilinear antialias, ImageNet norm, x_norm_patchtokens -> [L,256,384] (single frame only)
vjepa21: V-JEPA 2.1 ViT-g (target_encoder extracted from vjepa2_1_vitg_384.pt, app/vjepa_2_1 build) -- the formal encoder
         (encoder confirmation 2026-12-16); same tubelet conventions as vjepa2.
vjepa2 : V-JEPA 2 ViT-g 256 (target_encoder extracted from vitg.pt). enc(frames) duplicates each frame into one tubelet
         (tubelet=dup); enc(frames, prev) puts (prev, frame) in time order into one tubelet (tubelet=pair, repository
         po_jepa.tubelet_probe.FrozenClipEncoder) -> [L,256,1408]
Paths: PEXAM_EXT (upstream clones, default /home/user/ext), PEXAM_WEIGHTS (default /home/user/weights), PEXAM_DEVICE (cpu/cuda).
"""
import importlib
import os
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

EXT = os.environ.get("PEXAM_EXT", "/home/user/ext")
W = os.environ.get("PEXAM_WEIGHTS", "/home/user/weights")
DEVICE = os.environ.get("PEXAM_DEVICE", "cpu")


def _head(p):
    return subprocess.run(["git", "-C", p, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def load(name, threads=4):
    torch.set_num_threads(threads)
    dev = torch.device(DEVICE)
    if name == "dinov2s":
        sys.path.insert(0, f"{EXT}/dinov2")
        assert _head(f"{EXT}/dinov2") == "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
        from dinov2.hub.backbones import dinov2_vits14
        model = dinov2_vits14(pretrained=False)
        model.load_state_dict(torch.load(f"{W}/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True), strict=True)
        model.eval().requires_grad_(False).to(dev)
        mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)

        @torch.no_grad()
        def enc(fr, prev=None):
            if prev is not None:
                raise ValueError("dinov2s is a single-frame encoder: no pair tubelet")
            x = torch.from_numpy(np.ascontiguousarray(fr)).to(dev).permute(0, 3, 1, 2).float()/255.
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
            return model.forward_features((x-mean)/std)["x_norm_patchtokens"].float().cpu().numpy()
        return enc, 384
    if name == "vjepa2":
        sys.path.insert(0, f"{EXT}/vjepa2")
        assert _head(f"{EXT}/vjepa2") == "204698b45b3712590f06245fbfba32d3be539812"
        ck = torch.load(f"{W}/A_target_encoder.pt", map_location="cpu", weights_only=True, mmap=True)
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ck["target_encoder"].items()}
        vt = importlib.import_module("src.models.vision_transformer")
        model = vt.vit_giant_xformers(img_size=256, patch_size=16, tubelet_size=2, num_frames=512, use_rope=True, use_sdpa=True,
                                      use_silu=False, wide_silu=True, uniform_power=True, use_activation_checkpointing=False)
        model.load_state_dict(sd, strict=True); del ck, sd
        model.eval().requires_grad_(False).to(dev)
        mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1)*255; std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)*255
        norm = lambda a: (torch.from_numpy(np.ascontiguousarray(a)).to(dev).permute(0, 3, 1, 2).float()-mean)/std

        @torch.no_grad()
        def enc(fr, prev=None):
            x = norm(fr)
            clip = x.unsqueeze(2).repeat(1, 1, 2, 1, 1) if prev is None else torch.stack((norm(prev), x), 2)
            return model(clip).float().cpu().numpy()
        return enc, 1408
    if name == "vjepa21":           # 正式编码器（编码器确认 12-16 08:16 UTC，预登记 §5e）：V-JEPA 2.1 ViT-g，视频路径，
        # 构建与 unified-plan/encoder-v21/scripts/enc_encode.py --enc B、pend_encode.py --enc Bpair 相同；权重 B_target_encoder.pt
        # （extract_encoder.py 从 vjepa2_1_vitg_384.pt 抽出的 target_encoder）；256×256 输入 → 16×16 token（插值 RoPE）
        sys.path.insert(0, f"{EXT}/vjepa2")
        assert _head(f"{EXT}/vjepa2") == "204698b45b3712590f06245fbfba32d3be539812"
        ck = torch.load(f"{W}/B_target_encoder.pt", map_location="cpu", weights_only=True, mmap=True)
        assert ck.get("source") in (None, "vjepa2_1_vitg_384.pt"), ck.get("source")
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ck["target_encoder"].items()}
        vt = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
        model = vt.vit_giant_xformers(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False,
                                      wide_SiLU=True, uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
        model.load_state_dict(sd, strict=True); del ck, sd
        model.eval().requires_grad_(False).to(dev)
        mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1)*255; std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)*255
        norm = lambda a: (torch.from_numpy(np.ascontiguousarray(a)).to(dev).permute(0, 3, 1, 2).float()-mean)/std

        @torch.no_grad()
        def enc(fr, prev=None):
            x = norm(fr)
            clip = x.unsqueeze(2).repeat(1, 1, 2, 1, 1) if prev is None else torch.stack((norm(prev), x), 2)
            return model(clip).float().cpu().numpy()
        return enc, 1408
    raise ValueError(name)

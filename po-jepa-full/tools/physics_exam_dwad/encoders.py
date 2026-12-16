"""Encoders for the physics-exam validation (prototype; same construction as unified-plan/encoder-v21/scripts/enc_encode.py).
dinov2s: DINOv2 ViT-S/14, 256->224 bilinear antialias, ImageNet norm, x_norm_patchtokens -> [L,256,384]
vjepa2 : V-JEPA 2 ViT-g 256 (target_encoder extracted from vitg.pt), frame duplicated into one tubelet -> [L,256,1408]
"""
import os, sys, importlib, subprocess
import numpy as np
import torch
from torch.nn import functional as F

EXT = os.environ.get("PEXAM_EXT", "/home/user/ext")
W = os.environ.get("PEXAM_WEIGHTS", "/home/user/weights")


def _head(p):
    return subprocess.run(["git", "-C", p, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def load(name, threads=4):
    torch.set_num_threads(threads)
    if name == "dinov2s":
        sys.path.insert(0, f"{EXT}/dinov2")
        assert _head(f"{EXT}/dinov2") == "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
        from dinov2.hub.backbones import dinov2_vits14
        model = dinov2_vits14(pretrained=False)
        model.load_state_dict(torch.load(f"{W}/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True), strict=True)
        model.eval().requires_grad_(False)
        mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1); std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)

        @torch.no_grad()
        def enc(fr):
            x = torch.from_numpy(np.ascontiguousarray(fr)).permute(0, 3, 1, 2).float()/255.
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
            return model.forward_features((x-mean)/std)["x_norm_patchtokens"].numpy()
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
        model.eval().requires_grad_(False)
        mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)*255; std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)*255

        @torch.no_grad()
        def enc(fr):
            x = (torch.from_numpy(np.ascontiguousarray(fr)).permute(0, 3, 1, 2).float()-mean)/std
            return model(x.unsqueeze(2).repeat(1, 1, 2, 1, 1)).numpy()
        return enc, 1408
    raise ValueError(name)


def encode_frames(enc, frames, chunk=16):
    return np.concatenate([enc(frames[i:i+chunk]) for i in range(0, len(frames), chunk)])

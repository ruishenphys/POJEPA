"""Encoding of rendered frames for the measurement chain, with the production rules of tools/encode_v7.py (two-frame
tubelet=pair: the feature of tick t is FrozenClipEncoder.encode_clip(preprocess(frame t-1), preprocess(frame t)); every
frame preprocessed with runtime.cache.preprocess_spec() and a CPU generator reset to simulation.preprocess_seed(tid)
under the generator's dataset string, so a rendered frame gets the same crop as the trajectory's cached frames).

`encode_truth` writes caches in the encode_v7 layout (<root>/<tid:04d>/raw_z.npy [65, 256, 1408] float16, states.npy) for
id blocks that the production encoder does not cover (smoke runs; the certification block if needed). `check_cache`
compares this module's rendering of a trajectory with an existing cache's manifest frame hashes (when present), so the
reference frames are drawn by the same code that drew the cached frames.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ... import datasets, simulation
from .scenes import dataset_string, generator


@contextlib.contextmanager
def active_dataset(gen_name: str):
    old = datasets._set_for_tests(datasets.parse(dataset_string(gen_name)))
    try:
        yield
    finally:
        datasets._set_for_tests(old)


class Encoder:
    """Pair encoder: real (V-JEPA 2.1 / 2 via po_jepa.encoders) or fake (tubelet_probe.fake_tubelet_encoder, CPU tests)."""

    def __init__(self, name="vjepa21", *, upstream_root=None, checkpoint=None, device="cpu", fake=False, batch=32):
        self.fake, self.batch, self.name = fake, batch, name
        if fake:
            from ... import tubelet_probe
            self.enc = tubelet_probe.fake_tubelet_encoder()
        else:
            from ... import encoders
            loaded = encoders.load_frozen(name, upstream_root=Path(upstream_root), checkpoint=Path(checkpoint))
            self.enc = encoders.frozen_encoder(loaded, device=device, pair=True)
            self.sha256 = loaded.report.sha256

    def pairs(self, gen_name: str, tid: int, prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
        """prev, cur [B, 256, 256, 3] uint8 frames of one trajectory -> [B, 256, 1408] float32."""
        prev, cur = torch.from_numpy(np.ascontiguousarray(prev)), torch.from_numpy(np.ascontiguousarray(cur))
        if self.fake:
            p = prev.permute(0, 3, 1, 2).float()/255.; c = cur.permute(0, 3, 1, 2).float()/255.
            return self.enc(torch.stack((p, c), 2)).float().numpy()
        from ... import vjepa
        from ...runtime import cache
        with active_dataset(gen_name):
            seed = simulation.preprocess_seed(int(tid))

        def pre(images):
            out = []
            for t in range(images.shape[0]):
                g = torch.Generator(device="cpu").manual_seed(seed)
                out.append(vjepa.preprocess_rgb(images[t:t+1], spec=cache.preprocess_spec(), generator=g))
            return torch.cat(out)
        a, b = pre(prev), pre(cur)
        out = []
        with torch.no_grad():
            for s in range(0, len(a), self.batch):
                out.append(self.enc.encode_clip(a[s:s+self.batch], b[s:s+self.batch]).float().cpu())
        return torch.cat(out).numpy()


def truth_frames(gen_name: str, tid: int) -> np.ndarray:
    """Frames of ticks -1..64 [66, 256, 256, 3] as the dataset draws them."""
    G = generator(gen_name)
    if G.legacy and int(tid) >= 2000:
        # [自定] legacy datasets only address ids < 2000: ids of the exam blocks are drawn by the same renderer
        # (scenes.Generator.render_states, pixel-identical to the dataset frames on ids < 2000, tests/test_e2_chain.py);
        # tick -1 repeats tick 0 (the feature of tick 0 is never scored)
        T = G.traj(int(tid))
        fr = G.render_states(int(tid), T.states, np.arange(len(T.states)))
        return np.concatenate([fr[:1], fr])
    if G.legacy:
        with active_dataset(gen_name):
            from ... import systems
            S = systems.REGISTRY[gen_name]
            if hasattr(S, "frames_with_prev"):
                return S.frames_with_prev(int(tid))[1]
            st, fr = S.frames(int(tid))
            return np.concatenate([fr[:1], fr])          # dup scene: the first frame repeated as its own previous frame
    a = G.adapter
    tr = a._truth(int(tid))
    return a.model.draw(np.asarray(tr["states"]), a.setup(int(tid)), 256)


def encode_truth(gen_name: str, ids, root, encoder: Encoder, overwrite=False) -> list:
    root = Path(root); done = []
    for tid in ids:
        folder = root/f"{int(tid):04d}"
        if (folder/"COMPLETE.json").exists() and not overwrite:
            if not encoder.fake and json.loads((folder/"COMPLETE.json").read_text()).get("fake_encoder"):
                raise ValueError(f"{folder}: cache written by the fake encoder; a real-encoder run must not reuse it "
                                 f"(use a fresh --features-root)")
            continue
        fr = truth_frames(gen_name, int(tid))
        z = encoder.pairs(gen_name, int(tid), fr[:-1], fr[1:])
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder/"raw_z.npy", z.astype(np.float16), allow_pickle=False)
        np.save(folder/"states.npy", generator(gen_name).traj(int(tid)).states, allow_pickle=False)
        feature_sha256 = hashlib.sha256((folder/"raw_z.npy").read_bytes()).hexdigest()   # binds provenance to raw_z (R1)
        (folder/"COMPLETE.json").write_text(json.dumps({
            "trajectory_id": int(tid), "generator": gen_name, "fake_encoder": encoder.fake, "writer": "physics_exam_v2.e2.encode",
            "encoder": getattr(encoder, "name", None), "encoder_sha256": getattr(encoder, "sha256", None),
            "feature_sha256": feature_sha256,
            "frame_sha256": [hashlib.sha256(f.tobytes()).hexdigest() for f in fr[1:]]}))
        done.append(int(tid))
    return done


def check_cache(gen_name: str, tid: int, root) -> dict:
    """Compare this module's truth frames with an encode_v7 manifest (frames[*].image_sha256) if the cache has one."""
    folder = Path(root)/f"{int(tid):04d}"
    for name in ("manifest.json", "COMPLETE.json"):
        p = folder/name
        if p.exists():
            m = json.loads(p.read_text())
            shas = [f.get("image_sha256") for f in m.get("frames", [])] or m.get("frame_sha256")
            if shas:
                fr = truth_frames(gen_name, int(tid))[1:]
                mine = [hashlib.sha256(f.tobytes()).hexdigest() for f in fr]
                k = min(len(mine), len(shas))
                return {"checked": k, "equal": int(sum(a == b for a, b in zip(mine[:k], shas[:k]))), "source": name}
    return {"checked": 0, "equal": 0, "source": None}

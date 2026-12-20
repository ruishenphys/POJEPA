"""ENC21 (2026-12-16): the frozen encoder is a dataset knob `encoder` (vjepa2 default, vjepa21 = V-JEPA 2.1 ViT-g).

docs/segments/ENC21.md. What is checked here (CPU, no weights):
- the knob: default not written (V-JEPA 2 strings, tags, caches unchanged), vjepa21 accepted on every scene, is_default and
  every frame/state ignore it (same physics, same pictures, same random streams);
- the registry: vjepa2 identity equals runtime/cache.CHECKPOINT_SHA / PUBLICATION;
- every cache reader (cache, long_cache, space_cache, timing_cache) wants the weights registered for the active dataset's
  encoder, so 2.1 features are never read as V-JEPA 2 ones (and back), and the training provenance names the actual weights;
- encode_v7 (fake encoder) writes encoder=vjepa21 datasets with the extra generator sources and finalize refuses a manifest
  encoded with the other encoder's weights;
- test variants cannot switch the encoder (transfer --test-variant, protocols.merged, plan_v7), the official V-JEPA 2-AC
  condition refuses 2.1 datasets.
The real 2.1 build is checked against the upstream source only when PO_JEPA_TEST_VJEPA2_ROOT points to a vjepa2 checkout
at the pinned commit (random weights, ~4 GB RAM); the real-weight check is recorded in the ENC21 handoff.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"tools"))
from po_jepa import datasets, encoders, protocols, systems, variants  # noqa: E402
from po_jepa.runtime import cache, long_cache, space_cache, timing_cache, workflow  # noqa: E402

V21 = encoders.REGISTRY["vjepa21"].checkpoint_sha256


@pytest.fixture
def active():
    old = datasets.active()
    yield lambda text: datasets._set_for_tests(datasets.parse(text))
    datasets._set_for_tests(old)


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(ROOT/"src"), OMP_NUM_THREADS="2")
    return env


# ---------------------------------------------------------------- registry and knob

def test_registry_vjepa2_is_the_locked_cache_identity():
    v2 = encoders.identity("vjepa2")
    assert (v2.checkpoint_sha256, v2.publication) == (cache.CHECKPOINT_SHA, cache.PUBLICATION)
    assert encoders.DEFAULT == "vjepa2" == variants.Variant().encoder and tuple(encoders.REGISTRY) == variants.ENCODERS
    assert V21 == "b417628f1618c8bd52c0f419800b802f65794288c6ef2ff85c1341a1ae587cba" and V21 != cache.CHECKPOINT_SHA
    with pytest.raises(ValueError, match="unknown encoder"):
        encoders.identity("dinov2")
    assert encoders.generator_sources("vjepa2") == ()
    assert encoders.generator_sources("vjepa21") == ("src/po_jepa/encoders.py", "src/po_jepa/vjepa21.py")


# Integration (DSET1 x ENC21): law-audit systems (variants.LAW_SYSTEMS) accept only LAW_KNOBS and are not wired to
# encode_v7 yet, so the encoder knob is checked on every other scene; see test_law_systems_reject_the_encoder_knob.
@pytest.mark.parametrize("system", [s for s in datasets.SYSTEMS if s not in variants.LAW_SYSTEMS])
def test_knob_parses_on_every_scene_and_default_is_not_written(system):
    base = "shape=ring" if system == "landscape" else ""
    v = variants.parse(system, ",".join(x for x in (base, "encoder=vjepa21") if x))
    assert v.encoder == "vjepa21" and v.is_default == variants.parse(system, base).is_default
    assert "encoder=vjepa21" in variants.format(system, v)
    v2 = variants.parse(system, ",".join(x for x in (base, "encoder=vjepa2") if x))
    assert variants.format(system, v2) == base and v2 == variants.parse(system, base)
    with pytest.raises(ValueError, match="encoder"):
        variants.parse(system, ",".join(x for x in (base, "encoder=dinov2") if x))


@pytest.mark.parametrize("system", variants.LAW_SYSTEMS)
def test_law_systems_take_the_encoder_knob(system):
    """P2 1385933 (2026-12-20): law systems take encoder (v1.4 scenes are encoded with V-JEPA 2.1, four-systems prereg 1.3);
    the default vjepa2 is not written, so existing law dataset strings are unchanged; other encoders are refused."""
    spec = variants._law.spec_versions(system)[-1]
    base = f"{'horizon=64,' if spec == 4 else ''}prand=train,spec={spec}"
    v = variants.parse(system, "encoder=vjepa21," + base)
    assert v.encoder == "vjepa21" and "encoder=vjepa21" in variants.format(system, v)
    assert variants.format(system, variants.parse(system, "encoder=vjepa2," + base)) == variants.format(system, variants.parse(system, base))
    with pytest.raises(ValueError, match="encoder"):
        variants.parse(system, "encoder=dinov2," + base)


def test_canonical_strings_and_tags():
    spec = datasets.parse("pendulum~encoder=vjepa21,prand=train,tubelet=pair:2000")
    assert spec.tag == "pendulum~encoder=vjepa21,prand=train,tubelet=pair-2000" and spec.calibration_tag == spec.tag
    assert datasets.parse("double_well~encoder=vjepa21:2000").tag == "double_well~encoder=vjepa21-2000"
    assert datasets.parse("double_well:2000").tag == "double_well-2000"        # V-JEPA 2 unchanged
    with pytest.raises(ValueError, match="规范形式"):
        datasets.DatasetSpec("pendulum", 2000, "tubelet=pair,encoder=vjepa21")
    assert datasets.parse("tabletop~encoder=vjepa21,tubelet=pair:2000").knobs.encoder == "vjepa21"


@pytest.mark.parametrize("scene,tid", [("double_well", 3), ("van_der_pol", 1), ("advection_diffusion", 2), ("push", 0),
                                       ("pendulum~tubelet=pair", 4), ("double_well~prand=train", 5), ("wave~tubelet=pair", 1)])
def test_encoder_knob_does_not_change_states_or_frames(active, scene, tid):
    """encoder changes nothing before the encoder: same hidden states and frames bit for bit (incl. the t = -1 frame)."""
    active(f"{scene}:40")
    states, frames = systems.get().frames(tid)
    pair = datasets.active().knobs.tubelet == "pair"
    prev = systems.get().frames_with_prev(tid) if pair else None
    system, _, knobs = scene.partition("~")
    active(f"{system}~{variants.format(system, variants.parse(system, ','.join(x for x in (knobs, 'encoder=vjepa21') if x)))}:40")
    s2, f2 = systems.get().frames(tid)
    assert np.array_equal(states, s2) and np.array_equal(frames, f2) and frames.dtype == f2.dtype
    assert systems.commanded_controls(tid).values.tolist() == systems.commanded_controls(tid).values.tolist()
    if pair:
        p2 = systems.get().frames_with_prev(tid)
        assert all(np.array_equal(a, b) for a, b in zip(prev, p2))


def test_commanded_controls_do_not_depend_on_encoder(active):
    active("double_well:40")
    a = systems.commanded_controls(7)
    active("double_well~encoder=vjepa21:40")
    b = systems.commanded_controls(7)
    assert np.array_equal(a.starts_ticks, b.starts_ticks) and np.array_equal(a.values, b.values)


# ---------------------------------------------------------------- caches

def _encode(tmp, variant, *extra, system="double_well", count=40, shard="0/40"):
    out = tmp/f"{system}~{variant}-{count}" if variant else tmp/f"{system}-{count}"
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), "encode", "--system", system,
                        *(("--variant", variant) if variant else ()), "--trajectories", str(count), "--output", str(out),
                        "--fake-encoder", "--device", "cpu", "--shard", shard, *extra],
                       env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return out


def _as_real(folder, sha):
    """A fake-encoder trajectory turned into one that claims real weights `sha` (as test_data8k._as_real does)."""
    m = json.loads((folder/"manifest.json").read_bytes())
    m["generation"].update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=sha,
                           encoder_load_report=dict(sha256=sha, encoder_key="target_encoder", strict=True,
                                                    missing_keys=[], unexpected_keys=[]))
    for name in ("manifest.json", "COMPLETE.json"):
        (folder/name).unlink()
    cache._write_json(folder/"manifest.json", m)
    cache._write_json(folder/"COMPLETE.json", dict(manifest_sha256=cache.file_sha(folder/"manifest.json")))
    return m


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("enc21")
    v21 = _encode(tmp, "encoder=vjepa21")
    v2 = _encode(tmp, "")
    return v2, v21


def test_encode_v7_writes_the_encoder_knob(caches):
    v2, v21 = caches
    m21 = json.loads((v21/"0000"/"manifest.json").read_bytes())
    m2 = json.loads((v2/"0000"/"manifest.json").read_bytes())
    assert m21["variant"] == "encoder=vjepa21" and "variant" not in m2
    src21, src2 = m21["generation"]["generator_source_sha256"], m2["generation"]["generator_source_sha256"]
    assert set(src21) - set(src2) == {"src/po_jepa/encoders.py", "src/po_jepa/vjepa21.py"} and set(src2) <= set(src21)
    assert "src/po_jepa/encoders.py" not in src2          # V-JEPA 2 manifests keep the old source list
    # same frames, same features (the fake encoder does not depend on the knob), same controls
    assert m21["frames"] == m2["frames"] and m21["controls"] == m2["controls"] and m21["feature_sha256"] == m2["feature_sha256"]


def test_reader_wants_the_registered_weights(caches, active, tmp_path):
    import shutil
    v2, v21 = caches
    a = tmp_path/"a"/"0000"; b = tmp_path/"b"/"0000"; c = tmp_path/"c"/"0000"
    shutil.copytree(v21/"0000", a); shutil.copytree(v2/"0000", b); shutil.copytree(v21/"0000", c)
    _as_real(a, V21); _as_real(b, cache.CHECKPOINT_SHA); _as_real(c, cache.CHECKPOINT_SHA)
    active("double_well~encoder=vjepa21:40")
    w = cache.read_window(a, start_tick=0, duration_cycles=1., expected_split="train", device="cpu")
    assert w.provenance["generation"]["encoder_checkpoint_sha256"] == V21
    assert cache.training_batch_fields(w)["provenance"]["encoder_checkpoint_sha256"] == V21
    with pytest.raises(ValueError, match="encoder/preprocess provenance"):
        cache.read_window(c, start_tick=0, duration_cycles=1., expected_split="train", device="cpu")   # 2.1 dataset, V-JEPA 2 weights
    with pytest.raises(ValueError):
        cache.read_window(b, start_tick=0, duration_cycles=1., expected_split="train", device="cpu")   # variant string differs
    active("double_well:40")
    w2 = cache.read_window(b, start_tick=0, duration_cycles=1., expected_split="train", device="cpu")
    assert cache.training_batch_fields(w2)["provenance"]["encoder_checkpoint_sha256"] == cache.CHECKPOINT_SHA
    with pytest.raises(ValueError):
        cache.read_window(a, start_tick=0, duration_cycles=1., expected_split="train", device="cpu")


@pytest.mark.parametrize("module,variant,extra", [(long_cache, "horizon=64", ()), (timing_cache, "fps=8", ()),
                                                  (space_cache, "resolution=192", ())])
def test_test_set_readers_want_the_registered_weights(module, variant, extra, active, tmp_path):
    """long/timing/space caches (test split only): the reader takes the registered weights of the active dataset's encoder
    and refuses the other encoder's weights for the same trajectory."""
    import shutil
    out = _encode(tmp_path, f"encoder=vjepa21,{variant}", "--splits", "test", shard="36/40")
    other = tmp_path/"other"/"0036"
    shutil.copytree(out/"0036", other)
    _as_real(out/"0036", V21)
    _as_real(other, cache.CHECKPOINT_SHA)
    active(f"double_well~encoder=vjepa21,{variant}:40")
    raw, m, _ = module.read_complete(out/"0036")
    assert m["generation"]["encoder_checkpoint_sha256"] == V21 and raw.shape[1:] in ((256, 1408), (144, 1408))
    with pytest.raises(ValueError, match="provenance"):
        module.read_complete(other)


def test_cache_modules_have_no_hard_coded_weights():
    for module in (long_cache, space_cache, timing_cache):
        assert "CHECKPOINT_SHA" not in Path(module.__file__).read_text()
    text = Path(cache.__file__).read_text()
    # the constant stays the V-JEPA 2 identity (DROID uses it); v7 reads and the training provenance use the knob
    assert text.count("encoders.checkpoint_sha256(") == 2 and "expected_sha" in text      # same-process reuse key + v7 reader
    assert 'window.provenance["generation"]["encoder_checkpoint_sha256"] if real else None' in text


# ---------------------------------------------------------------- finalize

def test_encoders_py_is_part_of_the_consumer_identity():
    """cache.py decides through encoders.py which weights the features must come from, so a change of the registry must
    change the training consumer identity (error list 2026-12-05: new files read by training go into consumer_sources)."""
    from po_jepa.runtime import data
    assert data.consumer_sources()["src/po_jepa/encoders.py"] == cache.file_sha(ROOT/"src/po_jepa/encoders.py")
    assert "src/po_jepa/vjepa21.py" not in data.consumer_sources()      # only the encode tools import the 2.1 builder


def test_finalize_refuses_the_other_encoders_weights(tmp_path):
    import shutil
    out = tmp_path/"double_well~encoder=vjepa21-40"
    _encode(tmp_path, "encoder=vjepa21", shard="0/1")
    for folder in sorted(p for p in out.iterdir() if p.is_dir()):
        _as_real(folder, V21)
    fin = [sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), "finalize", "--system", "double_well", "--variant",
           "encoder=vjepa21", "--trajectories", "40", "--output", str(out)]
    r = subprocess.run(fin, env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    report = json.loads((out/"report.json").read_bytes())
    assert report["encoder"] == "vjepa21" and report["variant"] == "encoder=vjepa21"
    _as_real(out/"0007", cache.CHECKPOINT_SHA)
    r = subprocess.run(fin, env=_env(), capture_output=True, text=True)
    assert r.returncode != 0 and "not the vjepa21 checkpoint" in r.stderr
    shutil.rmtree(out)


def test_finalize_report_of_vjepa2_has_no_encoder_entry(tmp_path):
    out = tmp_path/"van_der_pol-40"
    _encode(tmp_path, "", system="van_der_pol", shard="0/1")
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/encode_v7.py"), "finalize", "--system", "van_der_pol",
                        "--trajectories", "40", "--output", str(out)], env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "encoder" not in json.loads((out/"report.json").read_bytes())


# ---------------------------------------------------------------- test variants and AC

def test_test_variants_cannot_switch_the_encoder():
    for text in ("encoder=vjepa21", "gain=2,encoder=vjepa2", " encoder=vjepa21"):
        with pytest.raises(ValueError, match="encoder"):
            workflow.refuse_tubelet_test_variant(text)
    workflow.refuse_tubelet_test_variant("prand=extrap")
    # test sets inherit the encoder of the training scene
    assert protocols.merged("double_well~encoder=vjepa21", "horizon=128") == "encoder=vjepa21,horizon=128"
    assert protocols.merged("pendulum~encoder=vjepa21,tubelet=pair", "fps=8") == "encoder=vjepa21,fps=8,tubelet=pair"
    for scene in ("double_well", "double_well~encoder=vjepa21"):
        with pytest.raises(ValueError, match="encoder"):
            protocols.merged(scene, "encoder=vjepa21")


def test_plan_v7_refuses_a_different_encoder():
    import plan_v7
    base, test = datasets.parse("pendulum~encoder=vjepa21,tubelet=pair:2000"), datasets.parse("pendulum~tubelet=pair:2000")
    with pytest.raises(SystemExit, match="encoder"):
        plan_v7.check_same_tubelet(base, test)
    plan_v7.check_same_tubelet(base, datasets.parse("pendulum~encoder=vjepa21,gain=2,tubelet=pair:2000"))


def test_official_ac_refuses_vjepa21_datasets(active, monkeypatch):
    from po_jepa.runtime import ac_training
    active("double_well~encoder=vjepa21:2000")
    monkeypatch.delenv(ac_training.CHECKPOINT_ENV, raising=False)
    with pytest.raises(ValueError, match="只用于 V-JEPA 2 特征"):
        ac_training.build("vjepa2_ac", "cpu")
    model, info = ac_training.build("vjepa2_ac_small", "cpu")        # the scratch AC baselines still train on 2.1 features
    assert info["parameters"] > 0
    active("double_well:2000")
    with pytest.raises(ValueError, match="官方权重"):                  # V-JEPA 2 path unchanged: asks for the checkpoint
        ac_training.build("vjepa2_ac", "cpu")


# ---------------------------------------------------------------- encoder construction

def test_load_frozen_vjepa2_branch_is_the_old_build(monkeypatch):
    """vjepa2 goes through exactly the old encode_v7 calls (architecture spec, SHA, publication, key rule)."""
    from po_jepa import vjepa
    seen = {}
    monkeypatch.setattr(vjepa, "build_encoder_architecture", lambda **kw: seen.setdefault("build", kw) and "build")
    monkeypatch.setattr(vjepa, "load_local_encoder", lambda build, *, checkpoint: seen.setdefault("load", (build, checkpoint)))
    encoders.load_frozen("vjepa2", upstream_root=Path("u"), checkpoint=Path("c"))
    assert seen["build"]["architecture"] == vjepa.EncoderArchitectureSpec(
        vjepa.UPSTREAM_COMMIT, "configs/train/vitg16/droid-256px-8f.yaml", "vit_giant_xformers", 256, 16, 2, 512,
        True, True, False, True, True, True)
    assert seen["build"]["upstream_root"] == Path("u") and seen["build"]["initialization_seed"] == 0
    assert seen["load"][1] == vjepa.LocalCheckpointSpec(Path("c"), cache.CHECKPOINT_SHA, cache.PUBLICATION, "target_encoder",
                                                        ("module.", "backbone."), True, (), ())


def test_vjepa21_fixed_rules():
    from po_jepa import vjepa, vjepa21
    a = vjepa21.architecture()
    assert (a.upstream_commit, a.model_name, a.construct_img_size, a.patch_size, a.tubelet_size, a.num_frames, a.use_rope,
            a.use_sdpa, a.use_silu, a.wide_silu, a.uniform_power, a.img_temporal_dim_size, a.interpolate_rope,
            a.modality_embedding) == (vjepa.UPSTREAM_COMMIT, "vit_giant_xformers", 384, 16, 2, 64, True, True, False, True,
                                      False, 1, True, True)
    spec = vjepa21.checkpoint_spec(Path("w.pt"))
    assert (spec.expected_sha256, spec.encoder_key, spec.strip_prefixes, spec.strict) == (V21, "target_encoder",
                                                                                         ("module.", "backbone."), True)
    from dataclasses import replace
    with pytest.raises(ValueError, match="architecture differs"):
        vjepa21.build_encoder_architecture(upstream_root=Path("."), architecture=replace(a, interpolate_rope=False),
                                           initialization_seed=0)


def test_read_entry_equals_torch_load(tmp_path):
    """The low-memory reader returns checkpoint[key] bit for bit as torch.load does: storage offsets, non-contiguous
    views, two tensors sharing one storage, several dtypes; tensors of other entries are never needed."""
    from po_jepa import vjepa21
    g = torch.Generator().manual_seed(0)
    base = torch.randn(7, 9, generator=g)
    entry = {"module.backbone.a": base, "module.backbone.b": base[2:, 1::2], "module.backbone.c": base.t(),
             "module.backbone.d": torch.arange(11, dtype=torch.int64)[3:], "module.backbone.e": torch.randn(5, generator=g).half(),
             "module.backbone.f": torch.randn(2, 3, 4, generator=g).permute(2, 0, 1)}
    path = tmp_path/"ck.pt"
    torch.save({"encoder": {"x": torch.randn(3, generator=g)}, "target_encoder": entry, "epoch": 3}, path)
    want = torch.load(path, map_location="cpu", weights_only=True)["target_encoder"]
    got = vjepa21.read_entry(path, "target_encoder")
    assert list(got) == list(want)
    for name in want:
        assert got[name].dtype == want[name].dtype and got[name].shape == want[name].shape
        assert got[name].stride() == want[name].stride() or got[name].is_contiguous()
        assert torch.equal(got[name], want[name]), name
    with pytest.raises((KeyError, ValueError)):
        vjepa21.read_entry(path, "predictor")
    # ENC21-fix1 (Codex ENC21-1b P3): outside the stated scope the reader refuses instead of returning the storage values
    z = torch.complex(torch.randn(3, generator=g), torch.randn(3, generator=g))
    for bad_name, bad in (("conj", z.conj()), ("neg", z.conj().imag)):
        assert bad.is_conj() or bad.is_neg()
        bad_path = tmp_path/f"{bad_name}.pt"
        torch.save({"target_encoder": {"x": bad}}, bad_path)
        again = torch.load(bad_path, weights_only=True)["target_encoder"]["x"]
        assert (again.is_conj(), again.is_neg()) == (bad.is_conj(), bad.is_neg())     # torch.load keeps the flag
        with pytest.raises(ValueError, match="plain dense"):
            vjepa21.read_entry(bad_path, "target_encoder")


def test_frozen_encoder_picks_the_tubelet_wrapper(monkeypatch):
    """Single frame duplicated -> FrozenFrameEncoder, tubelet=pair -> FrozenClipEncoder, native resolution -> the native
    classes; all with the cache preprocessing and no autocast (same wrappers for both encoders)."""
    from po_jepa import native_encoder, tubelet_probe, vjepa
    seen = []
    for mod, name in ((vjepa, "FrozenFrameEncoder"), (tubelet_probe, "FrozenClipEncoder"),
                      (native_encoder, "NativeFrameEncoder"), (native_encoder, "NativeClipEncoder")):
        monkeypatch.setattr(mod, name, (lambda n: lambda loaded, **kw: seen.append((n, loaded, kw)) or n)(name))
    dev = torch.device("cpu")
    assert encoders.frozen_encoder("L", device=dev, pair=False) == "FrozenFrameEncoder"
    assert encoders.frozen_encoder("L", device=dev, pair=True) == "FrozenClipEncoder"
    assert encoders.frozen_encoder("L", device=dev, pair=False, resolution=192) == "NativeFrameEncoder"
    assert encoders.frozen_encoder("L", device=dev, pair=True, resolution=320) == "NativeClipEncoder"
    common = dict(preprocess=cache.preprocess_spec(), encoder_device=dev, autocast_dtype=None)
    assert [s[2] for s in seen] == [common, common, dict(common, resolution=192), dict(common, resolution=320)]
    assert all(s[1] == "L" for s in seen)


UPSTREAM = os.environ.get("PO_JEPA_TEST_VJEPA2_ROOT")


@pytest.mark.skipif(not UPSTREAM, reason="set PO_JEPA_TEST_VJEPA2_ROOT to a vjepa2 checkout at the pinned commit")
def test_vjepa21_build_matches_the_hub_construction():
    """Random-weight 2.1 build from the upstream source: 16x16 tokens of width 1408 for a 256 tubelet; a duplicated frame
    and a (prev, cur) pair go through the video path; RoPE positions at 256 equal the uninterpolated ones."""
    from po_jepa import tubelet_probe, vjepa, vjepa21
    build = vjepa21.build_encoder_architecture(upstream_root=Path(UPSTREAM), architecture=vjepa21.architecture(),
                                               initialization_seed=0)
    enc = build.encoder.eval()
    hub = sys.modules["app.vjepa_2_1.models.vision_transformer"].vit_giant_xformers(
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False, wide_SiLU=True,
        uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
    assert set(hub.state_dict()) == set(enc.state_dict())
    assert all(hub.state_dict()[k].shape == v.shape for k, v in enc.state_dict().items())
    loaded = vjepa.LoadedEncoder(enc, vjepa.CheckpointReport(Path("w"), V21, "target_encoder", (), (), True, build.architecture))
    kw = dict(preprocess=cache.preprocess_spec(), encoder_device=torch.device("cpu"), autocast_dtype=None)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 3, 256, 256, generator=g)
    dup = vjepa.FrozenFrameEncoder(loaded, **kw).encode_target(x, target_time_seconds=torch.zeros(1, dtype=torch.float64)).raw_z
    clip = tubelet_probe.FrozenClipEncoder(loaded, **kw).encode_clip(x, x)
    assert dup.shape == (1, 256, 1408) and torch.equal(dup, clip)
    with torch.no_grad():
        hub.load_state_dict(enc.state_dict())
        assert torch.equal(hub.eval()(x.unsqueeze(2).repeat(1, 1, 2, 1, 1)), dup)

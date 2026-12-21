"""CPU throughput harness for PO-JEPA training data path + one update (read-only use of the repo).

Usage: python harness.py <phase> [...]
  phases: data | sha | provenance | update | all
Uses a fake-encoder 65-frame cache made by tools/encode_v7.py --fake-encoder (oscillator_net horizon=64 tubelet=pair,
a registered-context dataset: same reader path long_cache/context_cache/scene_data as the kinematics run, same
47 MB float16 per-trajectory file, same K=32 context).
"""
import copy, cProfile, io, json, os, pstats, random, shutil, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("PERF_REPO", HERE.parent/"po-jepa-full"))   # repo under test
FEAT = Path(os.environ.get("PERF_FEAT", HERE/"feat"/"m1"))   # fake-encoder cache, see README
sys.path.insert(0, str(REPO/"src"))

for k in list(os.environ):
    if k.startswith("PO_JEPA_"):
        del os.environ[k]
ENV = dict(PO_JEPA_PROTOCOL="v7", PO_JEPA_UPDATES="500", PO_JEPA_TEMPORAL_PARTITION="dyadic", PO_JEPA_READOUT_INIT="xavier",
           PO_JEPA_COMPLEMENT="shared", PO_JEPA_READOUT_INVERSE="b", PO_JEPA_BOUNDED_EXPANSION="be", PO_JEPA_SCALE="1m",
           PO_JEPA_STRUCTURE="lf", PO_JEPA_SCENE_CONTEXT="32")
os.environ.update(ENV)

import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("HARNESS_THREADS", "8")))

from po_jepa import datasets
from po_jepa.runtime import cache, checks, data, long_cache, context_cache, scene_data, learning, training

M1 = datasets.parse("oscillator_net~horizon=64,prand=train,spec=1,tubelet=pair:2000")
datasets._set_for_tests(M1)

OUT = {}


def log(key, value):
    OUT[key] = value
    print(f"{key}: {value}", flush=True)


def profile(fn, title, n=40):
    pr = cProfile.Profile()
    pr.enable(); t = time.perf_counter(); r = fn(); dt = time.perf_counter()-t; pr.disable()
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(n)
    text = s.getvalue()
    (HERE/f"prof-{title}.txt").write_text(text, encoding="utf-8")
    print(f"--- cProfile {title} (wall {dt:.3f}s under profiler) -> prof-{title}.txt", flush=True)
    return r


# ---- sha counter: every cache.file_sha call (count + bytes) ----
SHA_LOG = []
_orig_sha = cache.file_sha


def counting_sha(path):
    t = time.perf_counter(); d = _orig_sha(path); SHA_LOG.append((str(path), Path(path).stat().st_size, time.perf_counter()-t)); return d


cache.file_sha = counting_sha


def sha_summary(reset=True):
    n = len(SHA_LOG); b = sum(x[1] for x in SHA_LOG); t = sum(x[2] for x in SHA_LOG)
    big = [x for x in SHA_LOG if x[1] > 1e6]
    r = dict(calls=n, bytes=b, seconds=round(t, 4), big_files=len(big), big_bytes=sum(x[1] for x in big))
    if reset: SHA_LOG.clear()
    return r


# ---- "real" fixture as tests/test_ctx32_registered_context.py::real ----
_orig_check = long_cache.check_manifest


def as_real(path, m, sha, spec):
    m = copy.deepcopy(m); g = m["generation"]
    g.update(evidence_role="real_frozen_encoder", encoder_checkpoint_sha256=cache.CHECKPOINT_SHA,
             encoder_load_report=dict(sha256=cache.CHECKPOINT_SHA, encoder_key="target_encoder", strict=True,
                                      missing_keys=[], unexpected_keys=[]))
    return _orig_check(path, m, sha, spec)


long_cache.check_manifest = as_real
ENCODED = sorted(int(p.name) for p in FEAT.iterdir() if p.is_dir())
SHAS = {tid: _orig_sha(FEAT/f"{tid:04d}"/"manifest.json") for tid in ENCODED}
_orig_approved = data.approved_cache_metadata
data.approved_cache_metadata = lambda root, **kw: dict(manifest_sha256_by_id=SHAS)
TRAIN = [t for t in ENCODED if M1.split_for(t) == "train"]


def make_rows(seed, b=None):
    b = int(os.environ.get("HARNESS_B", "8")) if b is None else b
    g = random.Random(seed); rows = []
    while len(rows) < b:
        tid = g.choice(TRAIN)
        first, last = datasets.usable_start_bounds(tid, M1)
        start = g.randint(first, last); dur = g.choice((1., 2., 4., 8.))
        if M1.window_allowed(tid, start, dur):
            rows.append(data.WindowQuery(tid, start, dur))
    return rows


def phase_data():
    print(f"train ids {TRAIN}; per-trajectory raw_z.npy bytes {(FEAT/'0000'/'raw_z.npy').stat().st_size}")
    rows = make_rows(0)
    # (a) cold: first touch of every training trajectory -> full verification (SHA of whole raw_z + isfinite)
    long_cache._VERIFIED.clear(); cache._VERIFIED_CACHE.clear(); SHA_LOG.clear()
    t = time.perf_counter(); batch = data.load_training_batch(FEAT, rows, device="cpu"); cold = time.perf_counter()-t
    log("a_load_training_batch_cold_s", round(cold, 3)); log("a_cold_sha", sha_summary())
    log("a_distinct_trajectories_in_batch", len({q.trajectory_id for q in rows}))
    # warm calls (verification cached in-process, like every update after the first touch)
    warm = []
    for i in range(5):
        r = make_rows(100+i)
        t = time.perf_counter(); batch = data.load_training_batch(FEAT, r, device="cpu"); warm.append(time.perf_counter()-t)
    log("a_load_training_batch_warm_s", [round(x, 3) for x in warm]); log("a_warm_sha_5calls", sha_summary())
    ctx = batch.raw_z.__dict__ if hasattr(batch.raw_z, "__dict__") else {}
    from po_jepa import scene_context as sc
    obs = sc.observation(batch.raw_z)
    log("a_batch_raw_z_shape", list(batch.raw_z.shape)); log("a_batch_context_frames_shape", list(obs.frames.shape))
    log("a_batch_context_bytes_fp32", obs.frames.numel()*4)
    profile(lambda: data.load_training_batch(FEAT, make_rows(200), device="cpu"), "a_load_training_batch_warm")
    SHA_LOG.clear()
    # sub-pieces, warm
    q = rows[0]; path = FEAT/f"{q.trajectory_id:04d}"
    def rep(fn, n=20):
        t = time.perf_counter()
        for _ in range(n): fn()
        return (time.perf_counter()-t)/n
    log("a1_context_cache_window_per_row_s", round(rep(lambda: context_cache.window(path, start_tick=q.start_tick, duration_cycles=q.duration_cycles,
        expected_split="train", device="cpu")), 5))
    for k in (0, 4, 8, 16, 32):
        log(f"a2_scene_observation_for_K{k}_per_row_s", round(rep(lambda: scene_data.observation_for(path, 40, k, device="cpu"), 10), 5))
    raw, m, _ = context_cache.complete(path)
    log("a3_memmap_fancy_index_32frames_to_fp32_s", round(rep(lambda: np.array(raw[np.arange(8, 40)], dtype=np.float32, copy=True), 10), 5))
    log("a4_scene_settings_per_row_s", round(rep(lambda: scene_data.scene_settings(), 200), 6))
    w = context_cache.window(path, start_tick=q.start_tick, duration_cycles=q.duration_cycles, expected_split="train", device="cpu")
    scene_data.attach_window(path, w, q.start_tick)
    log("a5_training_batch_fields_per_row_s", round(rep(lambda: cache.training_batch_fields(w), 20), 5)); log("a5_sha_per_row", sha_summary())
    log("a6_consumer_sources_s", round(rep(lambda: data.consumer_sources(), 20), 5)); log("a6_sha", sha_summary())
    ws = data.load_windows(FEAT, rows, split="train", device="cpu")
    t = time.perf_counter(); data.collate_windows(ws); log("a7_collate_windows_s", round(time.perf_counter()-t, 3)); log("a7_sha", sha_summary())
    t = time.perf_counter(); data.load_windows(FEAT, rows, split="train", device="cpu"); log("a8_load_windows_s", round(time.perf_counter()-t, 3))
    # (b) write_collections and (c) file_sha of learning.py, plus full learning._learning_batch
    tmp = Path(tempfile.mkdtemp(dir=HERE))
    try:
        wc = []
        for i in range(5):
            b = data.load_training_batch(FEAT, make_rows(300+i), device="cpu")
            t = time.perf_counter(); data.write_collections(b, tmp/"source-collections"); wc.append(time.perf_counter()-t)
        log("b_write_collections_s", [round(x, 4) for x in wc])
        sizes = [p.stat().st_size for p in (tmp/"source-collections").iterdir()]
        log("b_collection_file_bytes_mean", int(sum(sizes)/len(sizes)))
        b = data.load_training_batch(FEAT, make_rows(400), device="cpu")
        profile(lambda: data.write_collections(b, tmp/"source-collections"), "b_write_collections")
        SHA_LOG.clear()
        t = time.perf_counter()
        for _ in range(100): cache.file_sha(learning.ROOT/"src/po_jepa/runtime/learning.py")
        log("c_file_sha_learning_py_s", round((time.perf_counter()-t)/100, 6)); SHA_LOG.clear()
        lb = []
        for i in range(3):
            t = time.perf_counter(); learning._learning_batch(FEAT, make_rows(500+i), torch.device("cpu"), tmp, "0"*64); lb.append(time.perf_counter()-t)
        log("ab_learning_batch_total_s", [round(x, 3) for x in lb]); log("ab_sha_3calls", sha_summary())
        profile(lambda: learning._learning_batch(FEAT, make_rows(600), torch.device("cpu"), tmp, "0"*64), "ab_learning_batch")
        SHA_LOG.clear()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def phase_sha():
    # (e) cold verification scaling with feature file size: file_sha MB/s and isfinite on memmap at realistic sizes
    tmp = Path(tempfile.mkdtemp(dir=HERE))
    try:
        for frames, dt, label in ((33, np.float16, "h32_fp16_24MB"), (65, np.float16, "h64_fp16_47MB"),
                                  (65, np.float32, "h64_fp32_94MB"), (129, np.float16, "h128_fp16_93MB")):
            p = tmp/f"{label}.npy"
            np.save(p, np.random.default_rng(0).standard_normal((frames, 256, 1408), dtype=np.float32).astype(dt))
            size = p.stat().st_size
            _orig_sha(p)  # page-cache warm
            t = time.perf_counter(); _orig_sha(p); sha_t = time.perf_counter()-t
            raw = np.load(p, allow_pickle=False, mmap_mode="r")
            t = time.perf_counter(); bool(np.isfinite(raw).all()); fin_t = time.perf_counter()-t
            log(f"e_{label}", dict(bytes=size, sha256_s=round(sha_t, 4), sha_MBps=round(size/sha_t/1e6, 1), isfinite_s=round(fin_t, 4)))
            p.unlink() if False else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # full cold read_complete of one real fake-encoded trajectory (sha + isfinite + controls + manifest)
    long_cache._VERIFIED.clear(); SHA_LOG.clear()
    t = time.perf_counter(); long_cache.read_complete(FEAT/"0000"); log("e_long_cache_read_complete_cold_s", round(time.perf_counter()-t, 3))
    log("e_read_complete_sha", sha_summary())
    long_cache._VERIFIED.clear()
    profile(lambda: long_cache.read_complete(FEAT/"0200"), "e_read_complete_cold")
    t = time.perf_counter(); long_cache.read_complete(FEAT/"0200"); log("e_long_cache_read_complete_warm_s", round(time.perf_counter()-t, 6))
    SHA_LOG.clear()


def phase_provenance():
    # protocol load / fixed-protocol verification (called per update by early_check + consistency_record interval lookup)
    t = time.perf_counter()
    for _ in range(10): cache.verify_fixed_protocol()
    log("e_verify_fixed_protocol_s", round((time.perf_counter()-t)/10, 5)); log("e_verify_fixed_protocol_sha_10", sha_summary())
    try:
        t = time.perf_counter()
        for _ in range(5): checks.load_protocol()
        log("e_load_protocol_s", round((time.perf_counter()-t)/5, 4)); log("e_load_protocol_sha_5", sha_summary())
        profile(lambda: checks.load_protocol(), "e_load_protocol", 30)
    except Exception as error:
        log("e_load_protocol_error", f"{type(error).__name__}: {error}")
    SHA_LOG.clear()
    # approved_cache_metadata with a synthetic complete-encode report (2000 records, like encode_v7 finalize), real function
    tmp = Path(tempfile.mkdtemp(dir=HERE))
    try:
        man = json.loads((FEAT/"0000"/"manifest.json").read_bytes())
        records = [dict(trajectory_id=t, split=M1.split_for(t), manifest_sha256="%064x" % t, evidence_role="real_frozen_encoder",
                        encode_batch=33, max_abs=12.3, relative_rounding_error=1e-4) for t in range(2000)]
        report = dict(status="passed", mode="encode_v7", system=M1.system, dataset_count=M1.count, variant=M1.variant,
                      id_space=M1.id_space, splits_encoded=["train", "validation", "test"], records=records)
        cache._write_json(tmp/"report.json", report)
        cache._write_json(tmp/"COMPLETE.json", dict(report_sha256=_orig_sha(tmp/"report.json")))
        log("e_synthetic_report_bytes", (tmp/"report.json").stat().st_size)
        try:
            t = time.perf_counter()
            for _ in range(5): _orig_approved(tmp, splits=("train",))
            log("e_approved_cache_metadata_s", round((time.perf_counter()-t)/5, 4))
        except Exception as error:
            log("e_approved_cache_metadata_error", f"{type(error).__name__}: {error}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    SHA_LOG.clear()


def phase_update():
    # (d) one full optimizer update of po_jepa_full via comparison.condition_step on CPU
    from po_jepa.runtime import comparison, monitors
    root = Path(tempfile.mkdtemp(dir=HERE))
    (root/"configs/train").mkdir(parents=True)
    for p in (REPO/"configs/train").iterdir():
        if p.is_file(): (root/"configs/train"/p.name).write_bytes(p.read_bytes())
    for sub in ("calibration", "expansion_budget", "coarse"):
        src = REPO/"configs"/sub
        if src.is_dir(): shutil.copytree(src, root/"configs"/sub, dirs_exist_ok=True)
    (root/"configs/calibration").mkdir(parents=True, exist_ok=True)
    checks.ROOT = root
    import yaml
    try:
        cal = checks.v7_calibration_path()
        if not cal.exists():
            cal.write_text(yaml.safe_dump(dict(sigma_z=0.7, time_weight=0.0, space_weight=6.445, rho=1.0, source="harness")), encoding="utf-8")
        log("d_calibration_file", cal.name)
        t = time.perf_counter(); model, loss = comparison.build_condition("po_jepa_full", torch.device("cpu"))
        log("d_build_condition_s", round(time.perf_counter()-t, 2))
        log("d_parameters", sum(p.numel() for p in model.parameters()))
        optimizer = comparison.make_optimizer(model); model.train()
        steps = int(os.environ.get("HARNESS_STEPS", "3"))
        times = []
        for i in range(steps):
            batch = data.load_training_batch(FEAT, make_rows(700+i, int(os.environ.get("HARNESS_B", "8"))), device="cpu")
            t = time.perf_counter(); r, scales = comparison._observed_update("po_jepa_full", model, optimizer, batch, loss, i)
            times.append(time.perf_counter()-t)
        log("d_observed_update_s", [round(x, 2) for x in times])
        batch = data.load_training_batch(FEAT, make_rows(800, int(os.environ.get("HARNESS_B", "8"))), device="cpu")
        profile(lambda: comparison._observed_update("po_jepa_full", model, optimizer, batch, loss, steps), "d_observed_update", 60)
        t = time.perf_counter()
        rec = monitors.consistency_record("po_jepa_full", model, batch, loss, 10, interval=10, fallback=comparison.consistency_share)
        log("d_consistency_record_measure_step_s", round(time.perf_counter()-t, 2))
        t = time.perf_counter(); checks.load_protocol(); log("d_load_protocol_s", round(time.perf_counter()-t, 4))
        log("d_sha", sha_summary())
    except Exception as error:
        import traceback; traceback.print_exc()
        log("d_error", f"{type(error).__name__}: {error}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    phases = sys.argv[1:] or ["all"]
    if "all" in phases: phases = ["data", "sha", "provenance", "update"]
    log("threads", torch.get_num_threads())
    for ph in phases:
        t = time.perf_counter(); globals()["phase_"+ph](); log(f"phase_{ph}_total_s", round(time.perf_counter()-t, 1))
    (HERE/f"results-{'-'.join(phases)}.json").write_text(json.dumps(OUT, indent=1, default=str), encoding="utf-8")

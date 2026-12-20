"""LC2-fix4 (Codex LC2-fix3): the learning-curve scoring chain with the real E2 / E3 / P2 modules.

P1 #1  the scoring process (tools/lc_score.py) runs the real context_predict.load_predictor on a run.py job layout
       (<out>/train/run/job/job.json) before po_jepa.datasets is imported, then scores with the real E2 window table,
       R1 readers and E3 answers. Only v7jobs.load_for_evaluation (the training-evidence check and checkpoint read,
       which need a real training run) is replaced in the child by a tiny context-32 model with a selected record.
P1 #2  score_table on a synthetic E2 WindowTable with real R1 readers, real E3 answers / scoring and a tiny P2
       predictor, checked against an independent recomputation; the dependency check before training.
P2 #4  the selected checkpoint identity comes from Predictor.selected.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from po_jepa import datasets
from po_jepa import learning_curve as lc
from po_jepa import learning_curve_io as lio
from po_jepa.runtime import context_predict as cp

from test_ctx32_registered_context import active, ctx32  # noqa: F401  (fixtures)
from test_cnorm_switches import tree  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
SMOKE = lc.load_layout(ROOT/"configs"/"learning_curve"/"lc_smoke_layout.json")
SELECTED = dict(step=500, mean=.25, checkpoint="checkpoints/step-000500.pt", checkpoint_sha256="ab"*32,
                checkpoint_provenance={"run": "tiny"})


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/"tools"/f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _features(pos, ticks, basis):
    """[len(ticks), 256, 1408] features carrying the first body position (two random directions) plus a tick term."""
    p = np.asarray(pos, np.float32)[list(ticks)].reshape(len(ticks), -1)
    z = np.einsum("tk,kab->tab", p[:, :2], basis[:2])
    return (z + np.asarray(ticks, np.float32)[:, None, None]*.01*basis[2]).astype(np.float32)


# ---------------------------------------------------------------- P1 #2: real scoring path, synthetic table ----
def test_lc2_fix4_real_scoring_path_on_a_synthetic_window_table(ctx32):  # noqa: F811
    from po_jepa.physics_exam_v2.e2 import readers, windows
    sys.path.insert(0, str(ROOT/"tests"))
    from lc2_tiny_model import tiny_ctx32_model
    tool = _tool("lc_train_eval")
    rng = np.random.default_rng(5)
    basis = rng.standard_normal((3, 256, 1408)).astype(np.float32)
    pos = {t: rng.uniform(10, 50, (65, 1, 2)) for t in range(5)}
    u = {t: rng.uniform(-.5, .5, (64, 2)) for t in range(5)}
    fit = (0, 16, 32, 48)
    r1 = readers.fit_r1(np.concatenate([_features(pos[t], fit, basis) for t in range(5)]),
                        np.concatenate([pos[t][list(fit)] for t in range(5)]), np.repeat(range(5), len(fit)), group="g1")

    def trajectory(t):
        return _features(pos[t], range(65), basis), u[t]
    rows = [(t, H, s) for t in (0, 1) for H in (8, 16) for s in (32, 40)]
    W = len(rows)
    tid = np.array([r[0] for r in rows]); hor = np.array([r[1] for r in rows]); st = np.array([r[2] for r in rows])
    y_start, y_end, y_cf = (rng.uniform(10, 50, (W, 1, 2)) for _ in range(3))
    elig = tid == 0
    cols = dict(trajectory_id=tid, code=np.array(["K9"]*W), group=np.array(["g1"]*W), n_bodies=np.ones(W, np.int64),
                start=st, horizon=hor, eligible=elig, donor=np.where(elig, 0, -1), y_start=y_start, y_prev=y_start,
                y_end=y_end, y_cf_prev=y_start, y_cf_end=y_cf,
                den_qa1=np.linalg.norm((y_end-y_start).reshape(W, -1), axis=1), den_qa2=np.full(W, 3.),
                contact=np.zeros(W, bool), collision=np.zeros(W, bool),
                keep_qa1=~((tid == 1) & (st == 40)), keep_qa2=elig.copy(),
                u_prime=rng.uniform(-.5, .5, (W, 32, 2)))
    # E2-fix4/4b add double-well bool columns (crossing, crossing_cf, crossing_any, well_changed): False for this K scene
    cols.update({a: np.zeros(W, bool) for a in windows.ARRAYS if a not in cols})
    table = windows.WindowTable(**{a: cols[a] for a in windows.ARRAYS})
    predictor = cp.Predictor(tiny_ctx32_model(), "po_jepa_full", {}, Path("."), torch.device("cpu"), dict(SELECTED))
    metrics, example = tool.score_table("K9", table, {"g1": r1}, tool.predictor_callable(predictor), trajectory,
                                        [0, 1], batch=3)
    assert set(metrics) == {"D_pos_T8", "D_pos_T16", "D_resp_T8", "D_resp_T16"}

    def read(t, s, uf):        # independent: one window through predict_window and R1
        z, uu = trajectory(t)
        out = cp.predict_window(predictor, torch.from_numpy(z[s-32:s+1]), torch.from_numpy(uu[s-32:s]).float(),
                                torch.from_numpy(np.asarray(uf)).float(), start_tick=s)
        return r1.read(out[-1].numpy()[None])[0]
    num1 = {T: [0., 0.] for T in (8, 16)}; den1 = {T: [0., 0.] for T in (8, 16)}
    num2 = {T: [0., 0.] for T in (8, 16)}
    for i, (t, H, s) in enumerate(rows):
        yhat = read(t, s, u[t][s:s+H])
        if cols["keep_qa1"][i]:
            num1[H][t] += float(np.linalg.norm(yhat-y_end[i])); den1[H][t] += float(cols["den_qa1"][i])
        if elig[i]:
            ycf = read(t, s, cols["u_prime"][i][:H])
            num2[H][t] += float(np.linalg.norm((ycf-yhat)-(y_cf[i]-y_end[i])))
    for T in (8, 16):
        assert metrics[f"D_pos_T{T}"]["trajectory_ids"] == [0, 1]
        assert metrics[f"D_pos_T{T}"]["numerator"] == pytest.approx(num1[T], rel=1e-4)
        assert metrics[f"D_pos_T{T}"]["denominator"] == pytest.approx(den1[T])
        assert metrics[f"D_resp_T{T}"]["numerator"] == pytest.approx(num2[T], rel=1e-4)
        assert metrics[f"D_resp_T{T}"]["denominator"] == pytest.approx([6., 0.])    # 2 QA2 windows of trajectory 0
    assert example["trajectory_id"] == 0 and example["horizon"] == 8 and len(example["y_pred"]) == 1


# ---------------------------------------------------------------- P1 #2: dependencies before training ----
def test_lc2_fix4_scoring_dependencies_are_checked(monkeypatch):
    tool = _tool("lc_train_eval")
    tool.check_scoring_dependencies()          # E2 and E3 are merged: everything present
    from po_jepa.physics_exam_v2 import answers
    monkeypatch.delattr(answers, "concat")
    with pytest.raises(ValueError, match="answers.concat"):
        tool.check_scoring_dependencies()
    monkeypatch.undo()
    monkeypatch.setattr(tool, "SCORER", [sys.executable, str(ROOT/"tools"/"absent_scorer.py")])
    with pytest.raises(ValueError, match="absent_scorer"):
        tool.check_scoring_dependencies()


# ---------------------------------------------------------------- P2 #4: selected checkpoint ----
def test_lc2_fix4_checkpoint_identity_is_the_selected_checkpoint():
    tool = _tool("lc_train_eval")
    p = cp.Predictor(torch.nn.Linear(1, 1), "po_jepa_full", {}, Path("job"), torch.device("cpu"), dict(SELECTED))
    ident = tool.checkpoint_identity(p)
    assert ident == dict(job_dir=str(Path("job")), condition="po_jepa_full", step=500, checkpoint=SELECTED["checkpoint"],
                         checkpoint_sha256=SELECTED["checkpoint_sha256"], validation_mean=.25)
    for bad in (None, {}, dict(SELECTED, step=None), dict(SELECTED, checkpoint_sha256=None)):
        with pytest.raises(ValueError, match="selected checkpoint"):
            tool.checkpoint_identity(cp.Predictor(torch.nn.Linear(1, 1), "po_jepa_full", {}, Path("job"),
                                                  torch.device("cpu"), bad))


def test_lc2_fix4_scoring_entry_refuses_a_process_with_datasets_imported(tmp_path):
    assert "po_jepa.datasets" in sys.modules
    (tmp_path/"s.json").write_text("{}")
    assert _tool("lc_score").main(["--spec", str(tmp_path/"s.json")]) == 2


# ---------------------------------------------------------------- P1 #1: the scoring process, real load_predictor ----
CHILD = r"""
import sys, types
sys.path[:0] = [{src!r}, {tools!r}, {tests!r}]
import lc_score
assert "po_jepa.datasets" not in sys.modules
import po_jepa.runtime as runtime
stub = types.ModuleType("po_jepa.runtime.v7jobs")
seen = []

def load_for_evaluation(condition, job_dir, device):
    # replaces only the training-evidence check and checkpoint read; the environment restore of load_predictor is real
    from po_jepa import datasets
    seen.append(datasets.active().tag)
    from lc2_tiny_model import tiny_ctx32_model
    return tiny_ctx32_model(), None, {selected!r}, None
stub.load_for_evaluation = load_for_evaluation
sys.modules["po_jepa.runtime.v7jobs"] = stub
runtime.v7jobs = stub
rc = lc_score.main(sys.argv[1:])
assert seen, "load_for_evaluation was not reached"
print("child dataset", seen[0])
raise SystemExit(rc)
"""


def test_lc2_fix4_scoring_process_loads_the_real_p2_predictor_on_a_run_py_layout(tmp_path):
    from po_jepa.physics_exam_v2.e2 import scenes
    key = next(k for k in SMOKE.scenes("kinematics") if "/" not in k)
    gen = lio.split_key(key)[0]
    pop = [int(t) for t in lio.resolve_validation_ids(gen, [key], SMOKE)[key][:3]]
    folder = lio.dataset_folder(tmp_path/"f", gen)
    G = scenes.generator(gen)
    basis = np.random.default_rng(7).standard_normal((3, 256, 1408)).astype(np.float32)
    for t in pop:
        d = lio.trajectory_folder(folder, t); d.mkdir(parents=True)
        np.save(d/"raw_z.npy", _features(G.traj(t).pos, range(65), basis).astype(np.float16))
        (d/"COMPLETE.json").write_text("{}")
    tag = datasets.parse(lio.dataset_string(gen)).tag
    job_dir = tmp_path/"prev"/"train"/"run"/"job"      # run.py --output <out>/train writes here
    job_dir.mkdir(parents=True)
    (job_dir/"job.json").write_text(json.dumps(dict(condition="po_jepa_full", dataset=tag, seed=2703, updates=500,
                                                    no_test_eval=True, variant=dict(  # the main structure of the ctx32 fixture
        scene_context="32", structure="lf", bounded_expansion="be", temporal_partition="dyadic", complement="shared",
        readout_inverse="b"))))
    child = tmp_path/"child.py"
    child.write_text(CHILD.format(src=str(ROOT/"src"), tools=str(ROOT/"tools"), tests=str(ROOT/"tests"), selected=SELECTED))
    spec = dict(system="kinematics", keys=[key], features_root=str(tmp_path/"f"), validation={key: pop},
                training_run=str(tmp_path/"prev"/"train"), device="cpu", batch=8, result=str(tmp_path/"score.json"))
    (tmp_path/"spec.json").write_text(json.dumps(spec))
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONUTF8="1", OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, str(child), "--spec", str(tmp_path/"spec.json")], capture_output=True, text=True,
                       env=env, timeout=900, cwd=str(ROOT))
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-4000:])
    assert f"child dataset {tag}" in r.stdout
    res = json.loads((tmp_path/"score.json").read_text(encoding="utf-8"))
    assert res["checkpoint"] == dict(job_dir=str(job_dir.resolve()), condition="po_jepa_full", step=500,
                                     checkpoint=SELECTED["checkpoint"], checkpoint_sha256=SELECTED["checkpoint_sha256"],
                                     validation_mean=.25)
    assert res["environment"]["PO_JEPA_DATASET"] == "{}:{}".format(*tag.rpartition("-")[::2])
    assert res["environment"]["PO_JEPA_NO_TEST_EVAL"] == "1"
    block = res["scenes"][key]
    assert {"D_pos_T8", "D_pos_T16"} <= set(block)
    assert all(v["trajectory_ids"] == pop and len(v["numerator"]) == 3 for v in block.values())
    assert res["scoring"][key]["window_sha256"] and res["scoring"][key]["readers"]
    print("windows", res["scoring"][key]["windows"])

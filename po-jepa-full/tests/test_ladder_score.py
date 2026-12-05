"""LSCORE（2026-12-05，Jerry 卡上定阶梯唯一主统计量和“不动”评测；Codex AUDIT1 #14/#17/#21）。

- tools/summarize_ladder.py 的主分数：测试集、16×16、直接预测，T = 1/2/4/8 各自 1 − mean d(条件)/mean d(identity)，四个平均 × 100；
  |差| < 2 点“分不出”。用虚构的任务目录（run.py run 的输出格式）核数值、窗口选择和准入。
- 阶梯任务文件每档每场景一条 identity、汇总段出主分数；补跑阶段 scale-identity。
"""
import json
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT/"tools"
sys.path.insert(0, str(TOOLS))
import make_small_validation_jobs as jobs  # noqa: E402
import summarize_ladder as ladder  # noqa: E402

VARIANT = dict(temporal_partition="dyadic", readout_init="xavier", complement="shared", readout_inverse="b",
               bounded_expansion="be", painter="on", scale="1m")
LABEL = "dyadic-invb-K16c-be-paint-s1m"
TIMES = (1., 2., 3., 4., 8., 12.)
TRAJ = (1800, 1801, 1802)
STARTS = (0, 10)


def queries():
    out = []
    for tid in TRAJ:
        for start in STARTS:
            for t in TIMES:
                for g in (16, 12, 8):
                    if g == 8 and t in (3., 12.):
                        continue
                    stratum = ("joint_heldout" if t in (3., 12.) else "grid_heldout") if g == 12 else ("time_heldout" if t in (3., 12.) else "id")
                    out.append(dict(trajectory_id=tid, start_tick=start, duration_cycles=t, grid_size=g, kind="point", stratum=stratum))
            out.append(dict(trajectory_id=tid, start_tick=start, duration_cycles=1., grid_size=8, kind="pair", stratum="id"))
    return out


def identity_distance(q):
    return 1.0 + .1*q["duration_cycles"] + .01*q["trajectory_id"] % 7 + .001*q["start_tick"]


def write_job(folder, condition, distance, *, seed=1703, dataset="van_der_pol-2000", updates=20000, variant=VARIANT,
              manifest=lambda q: f"m{q['trajectory_id']}", drop=0, fail=None, nested=True, keep=lambda q: True):
    """run.py run 的输出：<folder>/run/job/{job.json, report.json, COMPLETE.json, evaluation/<条件>/{registration.json, rows/}}。"""
    job = folder/"run"/"job" if nested else folder
    rows = job/"evaluation"/condition/"rows"
    rows.mkdir(parents=True)
    meta = dict(condition=condition, dataset=dataset, seed=seed, updates=updates, variant=variant)
    (job/"job.json").write_text(json.dumps(meta))
    (job/"report.json").write_text(json.dumps(dict(job=meta, training=dict(completed_updates=0 if condition == "identity" else updates))))
    (job/"COMPLETE.json").write_text("{}")
    qs = [q for q in queries() if keep(q)]
    (job/"evaluation"/condition/"registration.json").write_text(json.dumps(dict(condition=condition, queries=qs)))
    for i, q in enumerate(qs[:len(qs)-drop]):
        if q["kind"] == "point":
            values = dict(future_jepa_distance=distance(q), tcd_normalized=.1, delta_act=0., tcd_frobenius=0., tcd_rms=0.,
                          tcd_per_second2=0., tcd_rms_per_second2=0.)
        else:
            values = dict(scd_normalized=.1)
        row = dict(query=q, condition=condition, seed=seed, status="ok", values=values, source=dict(actual_manifest_sha256=manifest(q)))
        if fail is not None and fail(q):
            row.update(status="failed", values=None)
        (rows/f"{i:05d}.json").write_text(json.dumps(row))
    return folder


def ratio_distance(ratios, other=5.0):
    """在 16×16、训练时长 T 上 = ratio[T] × identity；其余格（T = 3、12，12×12、8×8）给一个很大的数，确认不进主分数。"""
    def d(q):
        if q["grid_size"] == 16 and q["duration_cycles"] in ratios:
            return ratios[q["duration_cycles"]]*identity_distance(q)
        return other*identity_distance(q)
    return d


def ladder_root(tmp_path, *, full=None, tf=None, label=LABEL, **identity_kw):
    root = tmp_path/label
    seed = root/"van_der_pol"/"seed1703"
    write_job(seed/"identity", "identity", identity_distance, **identity_kw)
    if full is not None:
        write_job(seed/"po_jepa_full", "po_jepa_full", ratio_distance(full))
    if tf is not None:
        write_job(seed/"matched_transformer", "matched_transformer", ratio_distance(tf))
    return root


def cells(summary, scene="van_der_pol", seed="1703"):
    return summary["results"][0]["scenes"][scene]["cells"][seed]


FULL = {1.: .70, 2.: .80, 4.: .90, 8.: .95}          # gain 30/20/10/5 → 16.25 点
TF = {1.: .72, 2.: .81, 4.: .91, 8.: .96}            # gain 28/19/9/4 → 15.0 点


def test_score_is_the_mean_gain_over_the_four_training_durations_at_grid16(tmp_path):
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, tf=TF)])
    assert s["problems"] == [] and s["missing"] == []
    c = cells(s)
    assert c["po_jepa_full"]["score"] == pytest.approx(100*(.30+.20+.10+.05)/4, abs=1e-9)
    assert c["matched_transformer"]["score"] == pytest.approx(100*(.28+.19+.09+.04)/4, abs=1e-9)
    g = c["po_jepa_full"]["gain_by_duration"]
    assert set(g) == {"1", "2", "4", "8"} and all(g[t]["windows"] == len(TRAJ)*len(STARTS) for t in g)
    comp = s["results"][0]["scenes"]["van_der_pol"]["comparisons"]
    assert [(x["a"], x["b"]) for x in comp] == [("po_jepa_full", "matched_transformer")]
    assert comp[0]["difference"] == pytest.approx(1.25) and comp[0]["call"] == "not distinguishable"
    assert comp[0]["difference_by_duration"]["1"] == pytest.approx(2.0)


def test_ratio_of_window_means_not_mean_of_ratios(tmp_path):
    """gain_T 是窗口平均距离之比（不是逐窗口比值的平均）：让模型在大距离窗口上差、小距离窗口上好，两种算法结果不同。"""
    root = tmp_path/LABEL
    seed = root/"van_der_pol"/"seed1703"
    write_job(seed/"identity", "identity", lambda q: 1.0 if q["trajectory_id"] == 1800 else 3.0)
    write_job(seed/"po_jepa_full", "po_jepa_full", lambda q: .5 if q["trajectory_id"] == 1800 else 3.0)
    g = cells(ladder.summarize([root]))["po_jepa_full"]["gain_by_duration"]["1"]["gain"]
    n = len(STARTS)
    assert g == pytest.approx(1-(n*.5+2*n*3.0)/(n*1.0+2*n*3.0))
    assert g != pytest.approx(1-(.5/1.0+2*1.0)/3)


@pytest.mark.parametrize("diff,call", [(1.999, "not distinguishable"), (-1.999, "not distinguishable"), (2.0, "po_jepa_full higher"),
                                       (-2.0, "matched_transformer higher"), (2.5, "po_jepa_full higher")])
def test_two_point_rule(diff, call):
    assert ladder.call(diff, "po_jepa_full", "matched_transformer") == call


def test_beats_by_more_than_two_points(tmp_path):
    s = ladder.summarize([ladder_root(tmp_path, full={1.: .6, 2.: .7, 4.: .8, 8.: .9}, tf=TF)])
    comp = s["results"][0]["scenes"]["van_der_pol"]["comparisons"][0]
    assert comp["difference"] == pytest.approx(25.0-15.0) and comp["call"] == "po_jepa_full higher"


def test_no_consistency_control_is_compared_with_full(tmp_path):
    root = ladder_root(tmp_path, full=FULL, tf=TF)
    write_job(root/"van_der_pol"/"seed1703"/"po_jepa_no_consistency", "po_jepa_no_consistency",
              ratio_distance({1.: .66, 2.: .76, 4.: .86, 8.: .91}))
    comp = {(x["a"], x["b"]): x for x in ladder.summarize([root])["results"][0]["scenes"]["van_der_pol"]["comparisons"]}
    assert comp[("po_jepa_no_consistency", "po_jepa_full")]["difference"] == pytest.approx(4.0)
    assert comp[("po_jepa_no_consistency", "po_jepa_full")]["call"] == "po_jepa_no_consistency higher"


def test_without_identity_there_is_no_score(tmp_path):
    root = ladder_root(tmp_path, full=FULL, tf=TF)
    import shutil
    shutil.rmtree(root/"van_der_pol"/"seed1703"/"identity")
    s = ladder.summarize([root])
    assert s["results"][0]["scenes"]["van_der_pol"]["cells"] == {} and any("identity" in p for p in s["problems"])


@pytest.mark.parametrize("break_", ["drop", "fail", "manifest", "registration", "subset", "variant", "seed", "dataset"])
def test_admission(tmp_path, break_):
    root = ladder_root(tmp_path, full=FULL)
    seed = root/"van_der_pol"/"seed1703"
    kw = dict(drop=dict(drop=1), fail=dict(fail=lambda q: q["trajectory_id"] == 1801 and q["duration_cycles"] == 4.),
              manifest=dict(manifest=lambda q: "other" if q["trajectory_id"] == 1802 else f"m{q['trajectory_id']}"),
              variant=dict(variant=dict(VARIANT, scale="3m")), seed=dict(seed=1704), dataset=dict(dataset="double_well-2000"),
              # 登记和行彼此一致，但比 identity 少一个 T=8、16×16 的窗口：不许在子集上算分
              subset=dict(keep=lambda q: not (q["trajectory_id"] == 1800 and q["start_tick"] == 0 and q["duration_cycles"] == 8.
                                              and q["grid_size"] == 16)),
              registration={})[break_]
    write_job(seed/"matched_transformer", "matched_transformer", ratio_distance(TF), **kw)
    if break_ == "registration":
        reg = seed/"matched_transformer"/"run"/"job"/"evaluation"/"matched_transformer"/"registration.json"
        r = json.loads(reg.read_text()); r["queries"] = r["queries"][:-1]; reg.write_text(json.dumps(r))
    s = ladder.summarize([root])
    c = cells(s)
    assert "po_jepa_full" in c and "matched_transformer" not in c, break_
    assert any("matched_transformer" in p for p in s["problems"]), break_
    assert s["results"][0]["scenes"]["van_der_pol"]["comparisons"] == []


def test_identity_with_a_different_feature_manifest_blocks_every_cell(tmp_path):
    root = ladder_root(tmp_path, full=FULL, tf=TF, manifest=lambda q: "x")
    s = ladder.summarize([root])
    assert cells(s) == {} if "1703" in s["results"][0]["scenes"]["van_der_pol"]["cells"] else True
    assert len([p for p in s["problems"] if "同一份特征" in p]) == 2


def test_unfinished_and_failed_runs_are_missing_not_problems(tmp_path):
    root = ladder_root(tmp_path, full=FULL)
    (root/"van_der_pol"/"seed1703"/"matched_transformer"/"run").mkdir(parents=True)          # 还在跑
    (root/"double_well"/"seed1703"/"po_jepa_full"/"run").mkdir(parents=True)
    (root/"double_well"/"seed1703"/"po_jepa_full"/"run"/"FAILED.json").write_text("{}")       # 发散
    s = ladder.summarize([root])
    assert {(m["scene"], m["condition"], m["reason"]) for m in s["missing"]} == {
        ("van_der_pol", "matched_transformer", "not finished"), ("double_well", "po_jepa_full", "failed (FAILED.json)")}
    assert "po_jepa_full" in cells(s)


def test_resumed_training_is_found(tmp_path):
    root = ladder_root(tmp_path, full=FULL)
    seed = root/"van_der_pol"/"seed1703"
    (seed/"matched_transformer"/"run").mkdir(parents=True)                                     # 中断的第一次
    write_job(seed/"matched_transformer-resume1", "matched_transformer", ratio_distance(TF))
    c = cells(ladder.summarize([root]))
    assert c["matched_transformer"]["score"] == pytest.approx(15.0)


def test_two_identity_seeds_must_agree(tmp_path):
    root = ladder_root(tmp_path, full=FULL)
    write_job(root/"van_der_pol"/"seed1704"/"identity", "identity", identity_distance, seed=1704)
    assert ladder.summarize([root])["problems"] == []
    write_job(root/"van_der_pol"/"seed1705"/"identity", "identity", lambda q: identity_distance(q)+1e-9, seed=1705)
    s = ladder.summarize([root])
    assert s["results"][0]["scenes"]["van_der_pol"]["cells"] == {} and any("identity" in p for p in s["problems"])


def test_identity_across_roots_and_data_suffix(tmp_path):
    a = ladder_root(tmp_path, full=FULL, tf=TF)
    b = ladder_root(tmp_path, full=FULL, label="dyadic-invb-K16c-be-paint-s1m-n8000", dataset="van_der_pol-8000")
    # b 的 po_jepa_full 用 2000 条的数据集 → 和结果根名的 8000 条不符，整个结果根不出分数
    s = ladder.summarize([a, b])
    assert any("8000" in p for p in s["problems"]) and s["results"][1]["scenes"] == {}
    import shutil
    shutil.rmtree(b)
    b = tmp_path/"dyadic-invb-K16c-be-paint-s1m-n8000"
    write_job(b/"van_der_pol"/"seed1703"/"identity", "identity", lambda q: identity_distance(q)*1.5, dataset="van_der_pol-8000")
    write_job(b/"van_der_pol"/"seed1703"/"po_jepa_full", "po_jepa_full", ratio_distance(FULL), dataset="van_der_pol-8000")
    s = ladder.summarize([a, b])
    assert s["results"][1]["scenes"]["van_der_pol"]["cells"]["1703"]["po_jepa_full"]["score"] > 0
    assert s["identity_checks"] == [dict(scene="van_der_pol", a=LABEL, b=b.name, equal=False, differing_windows=4*len(TRAJ)*len(STARTS))]
    assert any("identity" in p for p in s["problems"])


def test_cli_writes_both_files(tmp_path):
    root = ladder_root(tmp_path, full=FULL, tf=TF)
    assert ladder.main(["--results", str(root), "--output", str(tmp_path/"out")]) == 0
    text = (tmp_path/"out"/"LADDER_SCORE.md").read_text(encoding="utf-8")
    assert "16.25" in text and "not distinguishable" in text and "只用来筛档位" in text
    data = json.loads((tmp_path/"out"/"ladder_score.json").read_text(encoding="utf-8"))
    assert data["tie_points"] == 2.0 and data["score_times"] == [1., 2., 4., 8.] and data["grid"] == 16


# ---------- 任务文件 ----------

def runs(lines):
    return [shlex.split(l) for l in lines if l.startswith("python run.py ")]


def arg(a, key):
    return a[a.index(key)+1]


def test_ladder_identity_lines_mirror_the_training_lines():
    lines = jobs.job_lines("scale-ladder", scales=("30m", "1m"), seeds=(1703, 1704))
    for tier in ("30m", "1m"):
        root = jobs.scale_root(tier)
        python = [a for a in runs(lines) if a[2] == "run" and arg(a, "--scale") == tier]
        ids = [a for a in python if arg(a, "--condition") == "identity"]
        assert [arg(a, "--system") for a in ids] == ["van_der_pol", "double_well"] and python[-2:] == ids    # 排在 -D 最后
        for a in ids:
            twin = next(b for b in python if arg(b, "--condition") == "po_jepa_full" and arg(b, "--system") == arg(a, "--system")
                        and arg(b, "--seed") == "1703")
            assert a == [x if x != "po_jepa_full" else "identity" for x in twin[:-1]] + [twin[-1].replace("/po_jepa_full", "/identity")]
            assert arg(a, "--output") == f"{root}/{arg(a, '--system')}/seed1703/identity"
        assert f"python tools/summarize_ladder.py --results {root} --output {root}/score-van_der_pol-double_well" in lines
    counts = {t: sum(l.startswith("python ") for l in jobs.job_lines("scale-ladder", scales=(t,))) for t in jobs.SCALE_TIERS}
    assert counts == {"1m": 13, "3m": 11, "10m": 11, "30m": 11}     # 运行包 §4 的 grep -c（原 8、1m 10；加 2 条 identity、1 条主分数）


def test_data_amount_control_has_identity_and_score():
    lines = jobs.job_lines("scale-data", scales=("30m",), scenes=("van_der_pol",))
    root = jobs.scale_data_root("30m")
    ids = [a for a in runs(lines) if a[2] == "run" and arg(a, "--condition") == "identity"]
    assert [arg(a, "--output") for a in ids] == [f"{root}/van_der_pol/seed1703/identity"]
    assert arg(ids[0], "--trajectories") == "8000"
    assert f"python tools/summarize_ladder.py --results {root} --output {root}/score-van_der_pol" in lines
    assert sum(l.startswith("python ") for l in lines) == 11      # 运行包 §8 的 grep -c


def test_scale_identity_stage(tmp_path):
    lines = jobs.job_lines("scale-identity", scales=("1m", "30m"), scenes=("double_well",))
    ids = runs(lines)
    assert [(arg(a, "--scale"), arg(a, "--condition")) for a in ids] == [("30m", "identity"), ("1m", "identity")]
    ladder_lines = jobs.job_lines("scale-ladder", scales=("30m", "1m"), scenes=("double_well",))
    assert all(" ".join(a) in ladder_lines for a in ids)            # 和阶梯任务文件里那两行逐字相同
    score = [l for l in lines if l.startswith("python tools/summarize_ladder.py")]
    assert score == [f"python tools/summarize_ladder.py --results {jobs.scale_root('30m')} --results {jobs.scale_root('1m')} "
                     f"--output {jobs.SCALE_OUT}/score-30m-1m-double_well"]
    import run_jobs
    path = tmp_path/"j.txt"; path.write_text("\n".join(lines)+"\n")
    assert [s["name"] for s in run_jobs.parse_sections(path)] == ["S30m-I", "S1m-I", "SZ"]
    for kwargs in (dict(scales=("1m",), scenes=("advection_diffusion",)), dict(scales=("2m",)), dict(scales=("1m",), conditions=("x",))):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-identity", **kwargs)
    with pytest.raises(SystemExit):
        jobs.main(["--stage", "scale-identity"])

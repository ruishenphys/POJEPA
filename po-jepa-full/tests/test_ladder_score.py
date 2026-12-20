"""LSCORE（2026-12-05，Jerry 卡上定阶梯唯一主统计量和“不动”评测；Codex AUDIT1 #14/#17/#21）。

- tools/summarize_ladder.py 的主分数：测试集、16×16、直接预测，T = 1/2/4/8 各自 1 − mean d(条件)/mean d(identity)，四个平均 × 100；
  |差| < 2 点“分不出”。用虚构的任务目录（run.py run 的输出格式）核数值、窗口选择和准入。
- 阶梯任务文件每档每场景一条 identity、汇总段出主分数；补跑阶段 scale-identity。
"""
import json
import shlex
from dataclasses import asdict, fields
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
# 测试用小数据集：40 条（测试段 36–39 四条，每条 5 个起点），正式查询集照 evaluation.build_index 的规则生成；阶梯的 2000 条
# 和它是同一套规则（test_formal_keys_equal_build_index 核两者相同）
N = 40
TRAJ = (36, 37, 38, 39)
STARTS = (0, 5, 10, 15, 20)


@pytest.fixture(autouse=True)
def small_ladder(monkeypatch):
    monkeypatch.setattr(ladder, "LADDER_BUDGET", dict(n=N, updates=20000))


def queries(n=N, stratum=False):
    """run.py 写的 query 是 dataclasses.asdict(EvaluationQuery)：五个字段，没有 stratum（它是由时长和网格推出的属性，
    test_fixture_query_fields_are_what_run_py_writes 核对）。stratum=True 时另写上 stratum（LSCORE 原来夹具的写法）。"""
    keys = sorted(ladder.formal_keys(f"van_der_pol-{n}"))
    return [dict(kind=k, trajectory_id=t, start_tick=s, duration_cycles=d, grid_size=g, **(dict(stratum=st) if stratum else {}))
            for k, t, s, d, g, st in keys]


def identity_distance(q):
    return 1.0 + .1*q["duration_cycles"] + .01*(q["trajectory_id"] % 7) + .001*q["start_tick"]


def write_job(folder, condition, distance, *, seed=1703, dataset=f"van_der_pol-{N}", updates=20000, variant=VARIANT,
              manifest=lambda q: f"m{q['trajectory_id']}", drop=0, fail=None, nested=True, keep=lambda q: True,
              row_edit=None, reg_condition=None, n=N, stratum=False, rollout=None):
    """run.py run 的输出：<folder>/run/job/{job.json, report.json, COMPLETE.json, evaluation/<条件>/{registration.json, rows/}}。

    16×16 单点行和 evaluation.point_metrics 一样另写 rollout_future_jepa_distance（has_rollout）：rollout(q)，默认等于直接距离
    （identity 两者按定义相同）。"""
    job = folder/"run"/"job" if nested else folder
    rows = job/"evaluation"/condition/"rows"
    rows.mkdir(parents=True)
    meta = dict(condition=condition, dataset=dataset, seed=seed, updates=updates, variant=variant)
    (job/"job.json").write_text(json.dumps(meta))
    (job/"report.json").write_text(json.dumps(dict(job=meta, training=dict(completed_updates=0 if condition == "identity" else updates))))
    (job/"COMPLETE.json").write_text("{}")
    qs = [q for q in queries(n, stratum) if keep(q)]
    (job/"evaluation"/condition/"registration.json").write_text(json.dumps(dict(condition=reg_condition or condition, queries=qs)))
    for i, q in enumerate(qs[:len(qs)-drop]):
        if q["kind"] == "point":
            values = dict(future_jepa_distance=distance(q), tcd_normalized=.1, delta_act=0., tcd_frobenius=0., tcd_rms=0.,
                          tcd_per_second2=0., tcd_rms_per_second2=0.)
            if q["grid_size"] == 16:
                values["rollout_future_jepa_distance"] = (rollout or distance)(q)
        else:
            values = dict(scd_normalized=.1)
        row = dict(query=q, condition=condition, seed=seed, status="ok", values=values, source=dict(actual_manifest_sha256=manifest(q)))
        if fail is not None and fail(q):
            row.update(status="failed", values=None)
        if row_edit is not None:
            row_edit(q, row)
        (rows/f"{i:05d}.json").write_text(json.dumps(row))
    return folder


def ratio_distance(ratios, other=5.0):
    """在 16×16、训练时长 T 上 = ratio[T] × identity；其余格（T = 3、12，12×12、8×8）给一个很大的数，确认不进主分数。"""
    def d(q):
        if q["grid_size"] == 16 and q["duration_cycles"] in ratios:
            return ratios[q["duration_cycles"]]*identity_distance(q)
        return other*identity_distance(q)
    return d


def ladder_root(tmp_path, *, full=None, tf=None, label=LABEL, full_roll=None, tf_roll=None, updates=20000, **identity_kw):
    root = tmp_path/label
    seed = root/"van_der_pol"/"seed1703"
    write_job(seed/"identity", "identity", identity_distance, updates=updates, **identity_kw)
    if full is not None:
        write_job(seed/"po_jepa_full", "po_jepa_full", ratio_distance(full), rollout=full_roll and ratio_distance(full_roll, other=7.0),
                  updates=updates)
    if tf is not None:
        write_job(seed/"matched_transformer", "matched_transformer", ratio_distance(tf), rollout=tf_roll and ratio_distance(tf_roll, other=7.0),
                  updates=updates)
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
    write_job(seed/"identity", "identity", lambda q: 1.0 if q["trajectory_id"] == 36 else 3.0)
    write_job(seed/"po_jepa_full", "po_jepa_full", lambda q: .5 if q["trajectory_id"] == 36 else 3.0)
    g = cells(ladder.summarize([root]))["po_jepa_full"]["gain_by_duration"]["1"]["gain"]
    n = len(STARTS)
    assert g == pytest.approx(1-(n*.5+3*n*3.0)/(n*1.0+3*n*3.0))
    assert g != pytest.approx(1-(.5/1.0+3*1.0)/4)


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


@pytest.mark.parametrize("break_", ["drop", "fail", "manifest", "registration", "subset", "variant", "seed", "dataset", "updates",
                                    "row_condition", "row_seed", "reg_condition", "metric_missing", "metric_type", "metric_negative",
                                    "failed_marker"])
def test_admission(tmp_path, break_):
    root = ladder_root(tmp_path, full=FULL)
    seed = root/"van_der_pol"/"seed1703"
    kw = dict(drop=dict(drop=1), fail=dict(fail=lambda q: q["trajectory_id"] == 37 and q["duration_cycles"] == 4.),
              manifest=dict(manifest=lambda q: "other" if q["trajectory_id"] == 38 else f"m{q['trajectory_id']}"),
              updates=dict(updates=2000),
              row_condition=dict(row_edit=lambda q, r: r.update(condition="po_jepa_full") if q["trajectory_id"] == 37 else None),
              row_seed=dict(row_edit=lambda q, r: r.update(seed=1705) if q["trajectory_id"] == 37 else None),
              reg_condition=dict(reg_condition="po_jepa_full"),
              metric_missing=dict(row_edit=lambda q, r: r["values"].pop("future_jepa_distance") if q["kind"] == "point" and q["grid_size"] == 16
                                  and q["duration_cycles"] == 2. and q["trajectory_id"] == 39 else None),
              metric_type=dict(row_edit=lambda q, r: r["values"].update(future_jepa_distance=True) if q["kind"] == "point"
                               and q["grid_size"] == 16 and q["duration_cycles"] == 4. and q["trajectory_id"] == 39 else None),
              metric_negative=dict(row_edit=lambda q, r: r["values"].update(future_jepa_distance=-.1) if q["kind"] == "point"
                                   and q["grid_size"] == 16 and q["duration_cycles"] == 8. and q["trajectory_id"] == 39 else None),
              failed_marker={},
              variant=dict(variant=dict(VARIANT, scale="3m")), seed=dict(seed=1704), dataset=dict(dataset="double_well-2000"),
              # 登记和行彼此一致，但比 identity 少一个 T=8、16×16 的窗口：不许在子集上算分
              subset=dict(keep=lambda q: not (q["trajectory_id"] == 36 and q["start_tick"] == 0 and q["duration_cycles"] == 8.
                                              and q["grid_size"] == 16)),
              registration={})[break_]
    write_job(seed/"matched_transformer", "matched_transformer", ratio_distance(TF), **kw)
    if break_ == "registration":
        reg = seed/"matched_transformer"/"run"/"job"/"evaluation"/"matched_transformer"/"registration.json"
        r = json.loads(reg.read_text()); r["queries"] = r["queries"][:-1]; reg.write_text(json.dumps(r))
    if break_ == "failed_marker":       # 同一尝试里既有 COMPLETE 又有 FAILED
        (seed/"matched_transformer"/"run"/"job"/"training").mkdir()
        (seed/"matched_transformer"/"run"/"job"/"training"/"FAILED.json").write_text("{}")
    s = ladder.summarize([root])
    c = cells(s)
    assert "po_jepa_full" in c and "matched_transformer" not in c, break_
    assert any("matched_transformer" in p for p in s["problems"]), break_
    assert s["results"][0]["scenes"]["van_der_pol"]["comparisons"] == []


def test_identity_with_a_different_feature_manifest_blocks_every_cell(tmp_path):
    root = ladder_root(tmp_path, full=FULL, tf=TF, manifest=lambda q: "x")
    s = ladder.summarize([root])
    assert s["results"][0]["scenes"]["van_der_pol"]["cells"] == {}
    assert len([p for p in s["problems"] if "同一份特征" in p]) == 2


def test_registration_must_be_the_formal_test_set(tmp_path):
    """Codex LSCORE1 F1：条件和 identity 一起只登记训练轨迹（或一起缩小）也不出分。"""
    root = tmp_path/LABEL
    seed = root/"van_der_pol"/"seed1703"
    for c, d in (("identity", identity_distance), ("po_jepa_full", ratio_distance(FULL)), ("matched_transformer", ratio_distance(TF))):
        write_job(seed/c, c, d, keep=lambda q: q["trajectory_id"] == 36)          # 一起缩小到一条测试轨迹
    s = ladder.summarize([root])
    assert s["results"][0]["scenes"] == {} or s["results"][0]["scenes"]["van_der_pol"]["cells"] == {}
    assert sum("固定查询集" in p for p in s["problems"]) == 3
    assert ladder.formal_keys(f"van_der_pol-{N}") and all(k[1] in TRAJ for k in ladder.formal_keys(f"van_der_pol-{N}"))


def test_zero_identity_does_not_stop_the_other_cells(tmp_path):
    """F3：identity 的距离全为 0 时这个场景不出分但汇总照常写出，另一个场景照常出分。"""
    root = ladder_root(tmp_path, full=FULL)
    dw = root/"double_well"/"seed1703"
    write_job(dw/"identity", "identity", lambda q: 0.0, dataset=f"double_well-{N}")
    write_job(dw/"po_jepa_full", "po_jepa_full", lambda q: 0.0, dataset=f"double_well-{N}")
    s = ladder.summarize([root])
    assert "po_jepa_full" in cells(s) and s["results"][0]["scenes"]["double_well"]["cells"] == {}
    assert any("不大于 0" in p for p in s["problems"])


def test_formal_keys_equal_build_index():
    from po_jepa import datasets
    from po_jepa.runtime import evaluation
    from summarize_small_validation import _key
    import make_small_validation_jobs as m
    assert ladder.LADDER_BUDGET != m.SCALE_TRAINING      # 测试里换成了小数据集；真值见下一行
    assert (2000, 20000) == (m.SCALE_TRAINING["n"], m.SCALE_TRAINING["updates"])
    assert (ladder.EVAL_TIMES, ladder.EVAL_TRAIN_TIMES) == (evaluation.TIMES, evaluation.TRAIN_TIMES)
    for n in (N, 2000, 8000):
        old = datasets._set_for_tests(datasets.DatasetSpec("double_well", n))
        try:
            written = [asdict(q) for q in evaluation.build_index()]           # run.py 写进 registration.json / 行的就是这个
            labelled = {_key(dict(vars(q), stratum=q.stratum)) for q in evaluation.build_index()}
        finally:
            datasets._set_for_tests(old)
        assert all("stratum" not in q for q in written)
        j = dict(expected_keys=[_key(q) for q in written], rows={}, duplicate_rows=0)
        assert {k[-1] for k in j["expected_keys"]} == {None}
        assert ladder.fill_strata(j) == []
        assert set(j["expected_keys"]) == labelled == ladder.formal_keys(f"double_well-{n}"), n
        assert len(j["expected_keys"]) == len(labelled)


def test_fixture_query_fields_are_what_run_py_writes():
    """夹具的 query 字段和 run.py 写的 asdict(EvaluationQuery) 一样（2026-12-12：LSCORE 的夹具多写了 stratum，真实行没有，
    官方汇总把机哥 95ccb7c 的 11 个格子全拒了）。"""
    from po_jepa.runtime import evaluation
    assert {f.name for f in fields(evaluation.EvaluationQuery)} == set(queries()[0])
    assert "stratum" not in {f.name for f in fields(evaluation.EvaluationQuery)}


def test_rows_without_stratum_score_like_rows_with_stratum(tmp_path):
    """写了 stratum 和没写的两种行（以及两边混着：identity 写了、模型没写）给出同一个分数。"""
    a = ladder.summarize([ladder_root(tmp_path/"a", full=FULL, tf=TF)])
    b = ladder.summarize([ladder_root(tmp_path/"b", full=FULL, tf=TF, stratum=True)])
    assert a["problems"] == b["problems"] == []
    assert cells(a)["po_jepa_full"]["score"] == cells(b)["po_jepa_full"]["score"]
    assert cells(a)["matched_transformer"]["score"] == cells(b)["matched_transformer"]["score"]
    assert cells(a)["po_jepa_full"]["score"] == pytest.approx(100*(.30+.20+.10+.05)/4, abs=1e-9)


def test_written_stratum_that_disagrees_with_duration_and_grid_is_a_problem(tmp_path):
    def wrong(q, r):
        if q["trajectory_id"] == 37 and q["grid_size"] == 16 and q["duration_cycles"] == 2.:
            r["query"] = dict(r["query"], stratum="time_heldout")
    root = tmp_path/LABEL
    seed = root/"van_der_pol"/"seed1703"
    write_job(seed/"identity", "identity", identity_distance)
    write_job(seed/"po_jepa_full", "po_jepa_full", ratio_distance(FULL), row_edit=wrong)
    s = ladder.summarize([root])
    assert any("po_jepa_full" in p and "stratum" in p for p in s["problems"])
    assert "po_jepa_full" not in s["results"][0]["scenes"]["van_der_pol"]["cells"].get("1703", {})


def test_rows_that_collide_after_filling_stratum_are_duplicates(tmp_path):
    """同一窗口一行没写 stratum、一行写了推出的 stratum：补齐后同键，算重复行，不静默保留一行。"""
    root = tmp_path/LABEL
    seed = root/"van_der_pol"/"seed1703"
    write_job(seed/"identity", "identity", identity_distance)
    folder = write_job(seed/"po_jepa_full", "po_jepa_full", ratio_distance(FULL))
    rows = folder/"run"/"job"/"evaluation"/"po_jepa_full"/"rows"
    first = json.loads((rows/"00000.json").read_text())
    first["query"]["stratum"] = ladder._stratum(first["query"]["duration_cycles"], first["query"]["grid_size"])
    (rows/"99999.json").write_text(json.dumps(first))
    s = ladder.summarize([root])
    assert any("po_jepa_full" in p and "重复" in p for p in s["problems"])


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
    """数据量对照的结果根（-n<条数>）：任务的数据集必须是那个条数。测试里用 -n200 代替 -n8000（同一规则，查询集小）。"""
    a = ladder_root(tmp_path, full=FULL, tf=TF)
    label = "dyadic-invb-K16c-be-paint-s1m-n200"
    b = ladder_root(tmp_path, full=FULL, label=label)            # identity、full 都是 40 条 → 和结果根名不符
    s = ladder.summarize([a, b])
    assert any("van_der_pol-200" in p for p in s["problems"]) and not any(
        e["cells"] for e in s["results"][1]["scenes"].values())
    import shutil
    shutil.rmtree(b)
    b = tmp_path/label
    write_job(b/"van_der_pol"/"seed1703"/"identity", "identity", lambda q: identity_distance(q)*1.5, dataset="van_der_pol-200", n=200)
    write_job(b/"van_der_pol"/"seed1703"/"po_jepa_full", "po_jepa_full", ratio_distance(FULL), dataset="van_der_pol-200", n=200)
    s = ladder.summarize([a, b])
    assert s["results"][1]["scenes"]["van_der_pol"]["cells"]["1703"]["po_jepa_full"]["score"] == pytest.approx(
        100*sum(1-r/1.5 for r in FULL.values())/4)
    # F5：两个根的主分数窗口集合不同（40 条和 200 条的测试段不同），不能报“相等”
    check = s["identity_checks"][0]
    assert check["equal"] is False and check["differing_windows"] > 0
    assert any("identity" in p and label in p for p in s["problems"])


def test_parse_root_label():
    """SCHED-fix1（Codex SCHED1 P2）：结果根名只解析一次：<变体>[-n<条数>][-u<步数>]，变体末尾可以是 -mr<k>。"""
    p = ladder.parse_root_label
    assert p(LABEL) == dict(variant=LABEL, data_suffix=None, n=N, updates=20000, arm=None, base_variant=None, problem=None)
    assert p(LABEL+"-n200-u40000") == dict(variant=LABEL, data_suffix="200", n=200, updates=40000, arm=None, base_variant=None, problem=None)
    assert p(LABEL+"-mr1-u60000") == dict(variant=LABEL+"-mr1", data_suffix=None, n=N, updates=60000, arm="-mr1", base_variant=LABEL,
                                         problem=None)
    assert p(LABEL+"-u40000-n200")["variant"] == LABEL+"-u40000"        # 顺序反了：-u 留在变体里，变体和任务对不上
    for bad in ("-u20000", "-u12345", "-mr1-u20000"):
        assert "步数后缀" in p(LABEL+bad)["problem"]


@pytest.mark.parametrize("suffix,rows,ok", [("-u40000", 40000, True), ("-u60000", 60000, True), ("", 20000, True),
                                            ("-u40000", 20000, False), ("-u40000", 60000, False), ("", 40000, False),
                                            ("-u60000", 40000, False)])
def test_updates_suffix_admits_only_its_budget(tmp_path, suffix, rows, ok):
    """SCHED（2026-12-20）：结果根名末尾 -u40000 / -u60000 = 这个根的步数预算；不写仍是 20000。预算不符的行不进主分数。"""
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, tf=TF, label=LABEL+suffix, updates=rows)])
    if ok:
        assert s["problems"] == [] and s["results"][0]["updates"] == rows
        assert cells(s)["po_jepa_full"]["score"] == pytest.approx(16.25) and cells(s)["po_jepa_full"]["completed_updates"] == rows
    else:
        assert not any(e["cells"] for e in s["results"][0]["scenes"].values())
        assert any(f"步数预算 {rows} 不是这个结果根的 {ladder.parse_root_label(LABEL+suffix)['updates']}" in x for x in s["problems"])


@pytest.mark.parametrize("suffix", ["-u20000", "-u12345"])
def test_invalid_updates_suffix_rejects_the_whole_root(tmp_path, suffix):
    rows = int(suffix[2:])
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, tf=TF, label=LABEL+suffix, updates=rows)])
    assert s["results"][0]["scenes"] == {} and any("步数后缀" in x and suffix in x for x in s["problems"])


def test_long_root_mixed_budget_rows(tmp_path):
    """-u40000 根里混进一条 60000 的 TF：TF 不进主分数、报问题；同根合法的 40000 LF 照出分数。"""
    root = ladder_root(tmp_path, full=FULL, label=LABEL+"-u40000", updates=40000)
    write_job(root/"van_der_pol"/"seed1703"/"matched_transformer", "matched_transformer", ratio_distance(TF), updates=60000)
    s = ladder.summarize([root])
    assert set(cells(s)) == {"po_jepa_full"} and any("步数预算 60000" in x for x in s["problems"])


def test_data_suffix_before_updates_suffix(tmp_path):
    """-n<条数> 写在 -u<步数> 前面；反过来写，变体对不上，不进主分数。"""
    for label, ok in ((LABEL+"-n200-u40000", True), (LABEL+"-u40000-n200", False)):
        b = tmp_path/label
        write_job(b/"van_der_pol"/"seed1703"/"identity", "identity", identity_distance, dataset="van_der_pol-200", n=200, updates=40000)
        write_job(b/"van_der_pol"/"seed1703"/"po_jepa_full", "po_jepa_full", ratio_distance(FULL), dataset="van_der_pol-200", n=200,
                  updates=40000)
        s = ladder.summarize([b])
        if ok:
            assert s["problems"] == [] and (s["results"][0]["dataset_size"], s["results"][0]["updates"]) == ("200", 40000)
            assert cells(s)["po_jepa_full"]["score"] == pytest.approx(16.25)
        else:
            assert not any(e["cells"] for e in s["results"][0]["scenes"].values()) and any("和结果根" in x for x in s["problems"])


def test_identity_agree_needs_the_same_windows(tmp_path):
    a = write_job(tmp_path/"a", "identity", identity_distance, nested=False)
    b = write_job(tmp_path/"b", "identity", identity_distance, nested=False, keep=lambda q: q["trajectory_id"] != 36)
    from summarize_small_validation import load_job
    ja, jb = load_job(a), load_job(b)
    assert ladder.identity_agree(ja, ja) == [] and len(ladder.identity_agree(ja, jb)) == 4*len(STARTS)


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
    assert counts == {"1m": 13, "3m": 11, "10m": 11, "30m": 11, "100m": 11}     # 运行包 §4 的 grep -c（原 8、1m 10；加 2 条 identity、1 条主分数）
    one = {t: sum(l.startswith("python ") for l in jobs.job_lines("scale-ladder", scales=(t,), scenes=(s,)))
           for t in jobs.SCALE_TIERS for s in ("van_der_pol", "double_well")}
    assert one == {"1m": 8, "3m": 7, "10m": 7, "30m": 7, "100m": 7}           # 单场景（Codex LSCORE1 F4：1m 是 8 条）
    assert sum(l.startswith("python ") for l in jobs.job_lines("scale-identity", scales=jobs.SCALE_TIERS, scenes=("double_well",))) == 6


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
    for kwargs in (dict(scales=("1m",), scenes=("advection_diffusion",)), dict(scales=("2m",)), dict(scales=("1m",), method="painterstop")):
        with pytest.raises(ValueError):
            jobs.job_lines("scale-identity", **kwargs)
    with pytest.raises(SystemExit):
        jobs.main(["--stage", "scale-identity"])


def test_interrupted_identity_is_rerun_not_resumed(tmp_path, monkeypatch):
    """Codex LSCORE1 F2：identity 写了 job.json 后中断，run_jobs 不改写成 resume（档位下入口不收），在 -resume1 重新 run。"""
    import run_jobs
    import importlib.util
    line = next(l for l in jobs.job_lines("scale-ladder", scales=("1m",), scenes=("double_well",)) if "--condition identity" in l)
    work = tmp_path/"work"/"full-model"/"po-jepa-full"
    work.mkdir(parents=True)
    out = work/shlex.split(line)[shlex.split(line).index("--output")+1]
    (out/"run"/"job").mkdir(parents=True)
    (out/"run"/"job"/"job.json").write_text("{}")                     # 开始过、没完成
    cmd, note = run_jobs.prepare(line, work)
    argv = shlex.split(cmd)
    assert argv[2] == "run" and "--resume-from" not in argv and arg(argv, "--output").endswith("/identity-resume1"), note
    spec = importlib.util.spec_from_file_location("run_lscore", ROOT/"run.py")
    entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
    seen = []
    monkeypatch.setattr(entry.subprocess, "run", lambda command, **kw: seen.append(command) or type("R", (), {"returncode": 0})())
    monkeypatch.chdir(work)
    Path(arg(argv, "--features-root")).mkdir(parents=True, exist_ok=True)
    for name in ("PO_JEPA_SCALE", "PO_JEPA_BOUNDED_EXPANSION"):
        monkeypatch.delenv(name, raising=False)
    assert entry.main(argv[2:]) == 0 and len(seen) == 1
    # 训练条件照旧续训
    train = next(l for l in jobs.job_lines("scale-ladder", scales=("1m",), scenes=("double_well",)) if "--condition po_jepa_full" in l)
    tout = work/arg(shlex.split(train), "--output")
    (tout/"run"/"job").mkdir(parents=True); (tout/"run"/"job"/"job.json").write_text("{}")
    assert shlex.split(run_jobs.prepare(train, work)[0])[2] == "resume"


# ---- LROLL（2026-12-13）：多步滚动分数和主分数并排报 ----
FULL_ROLL = {1.: .70, 2.: .75, 4.: .80, 8.: .90}     # T=1 和直接相同；gain 30/25/20/10 → 21.25 点
TF_ROLL = {1.: .72, 2.: .95, 4.: 1.05, 8.: 1.20}     # gain 28/5/−5/−20 → 2.0 点


def test_rollout_score_uses_the_main_windows_and_identity_denominator(tmp_path):
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, tf=TF, full_roll=FULL_ROLL, tf_roll=TF_ROLL)])
    assert s["problems"] == [] and s["rollout_problems"] == []
    c = cells(s)
    # 主分数不变
    assert c["po_jepa_full"]["score"] == pytest.approx(16.25) and c["matched_transformer"]["score"] == pytest.approx(15.0)
    assert c["po_jepa_full"]["rollout_score"] == pytest.approx(100*(.30+.25+.20+.10)/4, abs=1e-9)
    assert c["matched_transformer"]["rollout_score"] == pytest.approx(100*(.28+.05-.05-.20)/4, abs=1e-9)
    r, g = c["po_jepa_full"]["rollout_gain_by_duration"], c["po_jepa_full"]["gain_by_duration"]
    assert set(r) == {"1", "2", "4", "8"}
    for t in r:     # 同一批窗口、同一个分母（identity 的直接距离）
        assert r[t]["windows"] == g[t]["windows"] == len(TRAJ)*len(STARTS) and r[t]["identity_mean"] == g[t]["identity_mean"]
    assert r["1"]["gain"] == g["1"]["gain"]
    comp = s["results"][0]["scenes"]["van_der_pol"]["comparisons"][0]
    assert comp["difference"] == pytest.approx(1.25) and comp["call"] == "not distinguishable"
    assert comp["rollout_difference"] == pytest.approx(21.25-2.0) and comp["rollout_call"] == "po_jepa_full higher"
    assert comp["rollout_difference_by_duration"]["8"] == pytest.approx(30.0)


def test_rollout_numerator_only_reads_grid16_training_durations(tmp_path):
    """T = 3、12 和 12×12、8×8 的格子给很大的滚动距离（other=7），不影响滚动分数。"""
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, full_roll={1.: .7, 2.: .7, 4.: .7, 8.: .7})])
    assert cells(s)["po_jepa_full"]["rollout_score"] == pytest.approx(30.0)


def test_missing_rollout_only_drops_the_rollout_score(tmp_path):
    root = ladder_root(tmp_path, full=FULL)
    seed = root/"van_der_pol"/"seed1703"

    def drop(q, row):
        if q["grid_size"] == 16 and q["duration_cycles"] == 4. and q["trajectory_id"] == 37 and row["values"]:
            del row["values"]["rollout_future_jepa_distance"]
    write_job(seed/"matched_transformer", "matched_transformer", ratio_distance(TF), row_edit=drop)
    s = ladder.summarize([root])
    c = cells(s)
    assert s["problems"] == [] and c["matched_transformer"]["score"] == pytest.approx(15.0)
    assert "rollout_score" not in c["matched_transformer"] and "rollout_score" in c["po_jepa_full"]
    assert len(s["rollout_problems"]) == 1 and "T=4 有 5 个窗口" in s["rollout_problems"][0]
    comp = s["results"][0]["scenes"]["van_der_pol"]["comparisons"][0]
    assert "rollout_difference" not in comp and comp["difference"] == pytest.approx(1.25)


def test_negative_rollout_distance_is_a_rollout_problem(tmp_path):
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, full_roll={1.: .7, 2.: -.1, 4.: .8, 8.: .9})])
    assert s["problems"] == [] and "rollout_score" not in cells(s)["po_jepa_full"]
    assert "T=2" in s["rollout_problems"][0]


def test_identity_rollout_must_equal_its_direct_distance(tmp_path):
    root = tmp_path/LABEL
    seed = root/"van_der_pol"/"seed1703"
    write_job(seed/"identity", "identity", identity_distance, rollout=lambda q: identity_distance(q)*(1+1e-9))
    write_job(seed/"po_jepa_full", "po_jepa_full", ratio_distance(FULL))
    s = ladder.summarize([root])
    assert s["problems"] == [] and cells(s)["po_jepa_full"]["score"] == pytest.approx(16.25)
    assert "rollout_score" not in cells(s)["po_jepa_full"]
    assert len(s["rollout_problems"]) == 1 and "这个场景不出滚动分数" in s["rollout_problems"][0]


def test_identity_without_rollout_values_still_gives_rollout_scores(tmp_path):
    """分母本来就是 identity 的直接距离；identity 行没写滚动距离时照算（核对只在写了时做）。"""
    root = tmp_path/LABEL
    seed = root/"van_der_pol"/"seed1703"

    def strip(q, row):
        if row["values"]:
            row["values"].pop("rollout_future_jepa_distance", None)
    write_job(seed/"identity", "identity", identity_distance, row_edit=strip)
    write_job(seed/"po_jepa_full", "po_jepa_full", ratio_distance(FULL), rollout=ratio_distance(FULL_ROLL))
    s = ladder.summarize([root])
    assert s["rollout_problems"] == [] and cells(s)["po_jepa_full"]["rollout_score"] == pytest.approx(21.25)


def test_rollout_shown_in_markdown(tmp_path):
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, tf=TF, full_roll=FULL_ROLL, tf_roll=TF_ROLL)])
    md = ladder.markdown(s)
    assert "| 1703 | po_jepa_full | 16.25 | 30.00 | 20.00 | 10.00 | 5.00 | 21.25 | 20 | 20000 |" in md     # 主表并排一列
    assert "| 1703 | po_jepa_full | 21.25 | 30.00 | 25.00 | 20.00 | 10.00 | 16.25 |" in md
    assert "| 1703 | po_jepa_full − matched_transformer | 19.25 |" in md


# ---- LROLL-fix1（Codex LROLL1 P1、P2）----
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_condition_rollout_keeps_the_main_score(tmp_path, bad):
    root = ladder_root(tmp_path, full=FULL)
    seed = root/"van_der_pol"/"seed1703"

    def edit(q, row):
        if q["grid_size"] == 16 and q["duration_cycles"] == 4. and q["trajectory_id"] == 37 and q["start_tick"] == 0 and row["values"]:
            row["values"]["rollout_future_jepa_distance"] = bad
    write_job(seed/"matched_transformer", "matched_transformer", ratio_distance(TF), row_edit=edit)
    s = ladder.summarize([root])
    c = cells(s)
    assert s["problems"] == [] and c["matched_transformer"]["score"] == pytest.approx(15.0)
    comp = s["results"][0]["scenes"]["van_der_pol"]["comparisons"][0]
    assert comp["difference"] == pytest.approx(1.25) and "rollout_difference" not in comp
    assert "rollout_score" not in c["matched_transformer"] and "rollout_score" in c["po_jepa_full"]
    assert len(s["rollout_problems"]) == 1 and "T=4 有 1 个窗口" in s["rollout_problems"][0]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_identity_rollout_keeps_the_main_scores(tmp_path, bad):
    s = ladder.summarize([ladder_root(tmp_path, full=FULL, tf=TF, full_roll=FULL_ROLL, tf_roll=TF_ROLL,
                                      rollout=lambda q: bad if q["duration_cycles"] == 2. else identity_distance(q))])
    c = cells(s)
    assert s["problems"] == [] and c["po_jepa_full"]["score"] == pytest.approx(16.25) and c["matched_transformer"]["score"] == pytest.approx(15.0)
    assert "rollout_score" not in c["po_jepa_full"] and "rollout_score" not in c["matched_transformer"]
    assert len(s["rollout_problems"]) == 1 and "这个场景不出滚动分数" in s["rollout_problems"][0]


def test_nonfinite_other_metric_still_blocks_the_main_score(tmp_path):
    """只放过滚动距离；别的指标非有限照旧挡主分数。"""
    root = ladder_root(tmp_path, full=FULL)
    seed = root/"van_der_pol"/"seed1703"

    def edit(q, row):
        if q["grid_size"] == 16 and q["duration_cycles"] == 4. and q["trajectory_id"] == 37 and q["start_tick"] == 0 and row["values"]:
            row["values"]["tcd_normalized"] = float("nan")
    write_job(seed/"matched_transformer", "matched_transformer", ratio_distance(TF), row_edit=edit)
    s = ladder.summarize([root])
    assert "matched_transformer" not in cells(s) and any("非有限" in p for p in s["problems"])


def test_every_identity_seed_rollout_is_checked(tmp_path):
    root = ladder_root(tmp_path, full=FULL, full_roll=FULL_ROLL)
    write_job(root/"van_der_pol"/"seed1704"/"identity", "identity", identity_distance, seed=1704,
              rollout=lambda q: identity_distance(q)*(1.1 if q["duration_cycles"] == 4. and q["trajectory_id"] == 36 else 1))
    s = ladder.summarize([root])
    assert s["problems"] == [] and cells(s)["po_jepa_full"]["score"] == pytest.approx(16.25)
    assert "rollout_score" not in cells(s)["po_jepa_full"]
    assert len(s["rollout_problems"]) == 1 and "identity 种子 1704" in s["rollout_problems"][0]

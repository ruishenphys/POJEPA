"""Stage 1 job table v3 (tools/make_stage1_v3_jobs.py) and the system-level collapse table (tools/collapse_stage1_v3.py).
Segment P6 / P6b, 2026-12-20; docs/segments/STAGE1_V3.md."""
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"t_{name}", ROOT/"tools"/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


jobs = _tool("make_stage1_v3_jobs")
col = _tool("collapse_stage1_v3")


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PO_JEPA_")}
    env.update(PYTHONPATH=str(ROOT/"src"))
    return env


def _run(*args, ok=True):
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/make_stage1_v3_jobs.py"), *args], env=_env(),
                       capture_output=True, text=True, cwd=ROOT)
    assert (r.returncode == 0) == ok, r.stderr
    return r.stdout.splitlines() if ok else r.stderr


def _decisions(tmp_path, counts=None, complete=True):
    d = tmp_path/"lc"
    d.mkdir(exist_ok=True)
    for s in jobs.SYSTEMS:
        keys = jobs.system_scenes(s)
        body = dict(format="lc-decision/1", complete=complete, final_counts={k: (counts or {}).get(k, 1600) for k in keys})
        if not complete:
            body["next_runs"] = [dict(role="add", seed=2703,
                                      scene_train_counts={k: 3200 if k == keys[0] else 1600 for k in keys})]
        (d/f"lc_decision_{s}.json").write_text(json.dumps(body))
    return d


def _commands(lines):
    out = []
    for line in lines:
        if line.startswith(jobs.DRAFT_PREFIX+"["):
            keys, _, cmd = line[len(jobs.DRAFT_PREFIX)+1:].partition("] ")
            out.append((cmd, set(keys.split(","))))
        elif line and not line.startswith("#"):
            out.append((line, set()))
    return out


def _all_stages(tmp_path, profile):
    d = _decisions(tmp_path)
    out = {}
    for st in jobs.STAGES:
        extra = ("--lc-decisions", str(d)) if st in ("lc-next", "encode-final", "reference", "train", "collapse", "answer") else ()
        out[st] = _run("--stage", st, "--draft", "--profile", profile, *extra)
    return out


# ---------------------------------------------------------------- units and scenes
def test_units_follow_the_textbook_registry():
    assert jobs.SYSTEMS == ("kinematics", "newton", "collisions", "rotation", "vibration")
    assert [len(jobs.system_scenes(s)) for s in jobs.SYSTEMS] == [3, 3, 5, 2, 5]
    assert sum(len(jobs.system_scenes(s)) for s in jobs.SYSTEMS) + 1 == 19          # 18 training scenes + double well
    assert jobs.system_scenes("collisions")[3] == "bouncing_balls"                   # C4 pinball, descriptive only
    assert jobs.DESCRIPTIVE_ONLY == {"collisions": ("bouncing_balls",)}
    assert jobs.generators("collisions") == ["unequal_collisions", "bouncing_balls"]
    assert jobs.generators("vibration") == ["spring_oscillator", "pendulum", "oscillator_net", "open_chain"]
    assert sorted(jobs.BOOTSTRAP_K.values()) == [1, 2, 3, 4, 5] and jobs.BOOTSTRAP_K["rotation"] == 5


# ---------------------------------------------------------------- manifest
def test_manifest_runs_and_contingency(tmp_path):
    m = jobs.manifest(jobs.DEFAULT_BLOCKS)
    runs = [tuple(r) for r in m["runs"]]
    assert len(runs) == len(set(runs)) == 2*6*3 + 2*6*3 + 2*3            # required + wm on 6 units, tabletop LF+TF
    assert {a for a, u, s in runs if u != jobs.TT_SYSTEM} == {"lf_full", "tf", "jepa_wm", "dino_wm"}
    assert {(a, s) for a, u, s in runs if u == jobs.TT_SYSTEM} == {(a, s) for a in ("lf_full", "tf") for s in jobs.SEEDS}
    assert m["tier"] == "3m" and m["updates"] == 20000 and m["seeds"] == [1703, 1704, 1705] and m["context_ticks"] == 32
    assert m["method_flags"] == "--structure lf"
    assert m["contingency"]["steps_in_order"] == [["drop_block", "tabletop"], ["reduce_seeds", "wm"]]
    assert m["contingency"]["never_dropped"] == ["lf_full", "tf", "jepa_wm", "dino_wm"]
    assert m["contingency"]["never_reduced"] == ["lf_full", "tf"] and m["contingency"]["reduced_seeds"] == [1703]
    assert set(m["replacement"]["arms"]) == {"tf", "jepa_wm", "dino_wm"} and m["replacement"]["seeds_in_order"] == [1706, 1707]
    full = jobs.manifest(jobs.BLOCKS)
    assert len(full["runs"]) == len(runs) + 2*6*3 and "tf_consistency" in full["replacement"]["arms"]
    assert "lf_no_consistency" not in full["replacement"]["arms"]
    digest = jobs.write_manifest(tmp_path/"m", jobs.DEFAULT_BLOCKS)
    assert jobs.write_manifest(tmp_path/"m", jobs.DEFAULT_BLOCKS) == digest            # idempotent
    with pytest.raises(SystemExit, match="frozen"):
        jobs.write_manifest(tmp_path/"m", jobs.BLOCKS)


def test_smoke_profile_does_not_touch_the_formal_numbers():
    f, s = jobs.PROFILES["formal"], jobs.PROFILES["smoke"]
    assert (f.updates, f.seeds, f.train_count) == (20000, (1703, 1704, 1705), None)
    assert s.smoke and s.seeds == (1703,) and s.results != f.results and s.features != f.features
    assert jobs.manifest(jobs.DEFAULT_BLOCKS)["runs"] == jobs.manifest(jobs.DEFAULT_BLOCKS, "formal")["runs"]
    sm = jobs.manifest(jobs.BLOCKS, "smoke")
    assert sm["profile"] == "smoke" and sm["seeds"] == [1703] and sm["updates"] == 500


# ---------------------------------------------------------------- tables
@pytest.mark.parametrize("profile", ["formal", "smoke"])
def test_every_stage_writes_a_draft(tmp_path, profile):
    tables = _all_stages(tmp_path, profile)
    for st, lines in tables.items():
        assert lines and lines[0].startswith("#"), st
        segs = [x for x in lines if x.startswith("# =====")]
        assert len(segs) == len(set(segs)), st
    train = _commands(tables["train"])
    runs = [c for c, _ in train if " run.py run " in f" {c} " and "--condition identity" not in c]
    seeds = jobs.PROFILES[profile].seeds
    n_arms_main = 6 if profile == "smoke" else 4                  # smoke runs every arm, incl. the 2x2 block
    assert len(runs) == n_arms_main*6*len(seeds) + 2*len(seeds)
    # every training line of a system unit has the 32-tick context, the tabletop lines never
    for c in runs:
        if "--system tabletop" in c:
            assert "--scene-context" not in c and "--updates" in c
        else:
            assert "--scene-context 32" in c
        assert f"--updates {jobs.PROFILES[profile].updates}" in c
        assert "--structure lf" in c and "--scale 3m" in c
    outs = [shlex.split(c)[shlex.split(c).index("--output")+1] for c, _ in train if "--output" in c]
    assert len(outs) == len(set(outs))


def test_formal_table_refuses_unmerged_interfaces(tmp_path):
    err = _run("--stage", "train", "--lc-decisions", str(_decisions(tmp_path)), ok=False)
    assert "TIERDW" in err and "--draft" in err


def test_counts_come_from_the_learning_curve(tmp_path):
    keys = jobs.system_scenes("kinematics")
    d = _decisions(tmp_path, counts={keys[0]: 3200, keys[1]: 800})
    lines = _commands(_run("--stage", "train", "--draft", "--lc-decisions", str(d)))
    k = [c for c, _ in lines if "--physics-system kinematics" in c and " run.py run " in f" {c} "]
    assert k and all(f"--scene-train-counts {keys[0]}=3200,{keys[1]}=800,{keys[2]}=1600" in c for c in k)
    dw = [c for c, _ in lines if "--system double_well" in c]
    assert dw and all("--trajectories 2000" in c and "--scene-train-counts" not in c for c in dw)


def test_incomplete_or_wrong_decisions_are_refused(tmp_path):
    d = _decisions(tmp_path, complete=False)
    assert "not complete" in _run("--stage", "train", "--draft", "--lc-decisions", str(d), ok=False)
    nxt = _commands(_run("--stage", "lc-next", "--draft", "--lc-decisions", str(d)))
    assert sum("lc_train_eval.py" in c for c, _ in nxt) == 5
    d = _decisions(tmp_path)
    bad = json.loads((d/"lc_decision_newton.json").read_text())
    bad.update(complete=True, final_counts={"push_single_puck": 1600})
    (d/"lc_decision_newton.json").write_text(json.dumps(bad))
    assert "exactly the scenes" in _run("--stage", "train", "--draft", "--lc-decisions", str(d), ok=False)
    assert "--lc-decisions is required" in _run("--stage", "train", "--draft", ok=False)


def test_reserve_lines(tmp_path):
    d = str(_decisions(tmp_path))
    lines = _commands(_run("--stage", "train", "--draft", "--lc-decisions", d, "--reserve", "tf:newton:1706,jepa_wm:kinematics:1707"))
    runs = [(c, k) for c, k in lines if " run.py " in f" {c} "]
    assert len(runs) == 2 and "--condition matched_transformer" in runs[0][0] and "--physics-system newton" in runs[0][0]
    assert not any("P2-RESERVE" in k for _, k in runs)             # fix4: run.py takes 1706/1707
    gate = [c for c, _ in lines if "--require-reserve" in c]
    assert gate == [c for c, _ in lines if "collapse_stage1_v3" in c] and "tf:newton:1706,jepa_wm:kinematics:1707" in gate[0]
    assert lines.index(next(x for x in lines if "--require-reserve" in x[0])) < lines.index(runs[0])
    assert not any("calibrate" in c for c, _ in lines)
    for bad, words in (("lf_full:newton:1706", "comparator"), ("tf:newton:1706,tf:newton:1707", "one replacement at a time"),
                       ("tf:tabletop:1706", "unit must be"), ("tf:newton:1708", "seeds are"),
                       ("tf_consistency:newton:1706", "not in --blocks")):
        assert words in _run("--stage", "train", "--draft", "--lc-decisions", d, "--reserve", bad, ok=False)


def _run_py_lines(profile, decisions):
    out = []
    for stage in ("encode", "calibrate", "train"):
        args = ["--stage", stage, "--draft", "--profile", profile]
        if stage == "train" and profile == "formal":
            args += ["--lc-decisions", decisions]
        out += [c for c, k in _commands(_run(*args)) if " run.py " in f" {c} " and not k]
    return out


def _check_run_py(run, lines, tmp_path, monkeypatch):
    feats = tmp_path/"f"
    feats.mkdir(exist_ok=True)

    class Done(Exception):
        pass

    def stop(*a, **k):
        raise Done
    with monkeypatch.context() as mp:    # patch subprocess.run only while run.py is checked: later _run calls need it
        mp.setattr(run.subprocess, "run", stop)
        for i, c in enumerate(lines):
            argv = shlex.split(c)
            argv = argv[argv.index("run.py")+1:]
            for flag in ("--features-root", "--training-run"):
                if flag in argv:
                    argv[argv.index(flag)+1] = str(feats)
            if "--output" in argv:
                argv[argv.index("--output")+1] = str(tmp_path/f"o{i}")
            try:
                run.main(argv)
            except Done:
                continue
            except SystemExit as e:
                raise AssertionError(f"run.py refused: {c}") from e
            raise AssertionError(f"run.py did not reach its subprocess: {c}")


def test_run_py_accepts_the_tabletop_lines(tmp_path, monkeypatch):
    """Every tabletop run.py line (no unmerged interface) passes run.py's own parser and gates."""
    lines = [c for c, k in _commands(_run("--stage", "train", "--draft", "--lc-decisions", str(_decisions(tmp_path))))
             if "--system tabletop" in c and not k]
    assert len(lines) == 2 + 7 + 4*7               # calibrate, check, 6 trainings + identity, 4 families x 7 conditions
    _check_run_py(_tool_run(), lines, tmp_path, monkeypatch)


@pytest.mark.parametrize("profile", ["formal", "smoke"])
def test_run_py_accepts_every_ready_line(tmp_path, monkeypatch, profile):
    """Every ready run.py line of the encode and train stages passes the P2 run.py parser and gates."""
    lines = _run_py_lines(profile, str(_decisions(tmp_path)))
    assert len(lines) > 10
    _check_run_py(_tool_run(), lines, tmp_path, monkeypatch)


def _tool_run():
    spec = importlib.util.spec_from_file_location("t_run", ROOT/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_threads_prefix():
    lines = _commands(_run("--stage", "encode", "--draft", "--threads", "8"))
    assert lines and all(c.startswith("PO_JEPA_THREADS=8 ") for c, _ in lines)


def test_expected_and_pin(tmp_path):
    out = _run("--write-expected", str(tmp_path/"x"))
    body = json.loads((tmp_path/"x"/"expected.json").read_text())
    assert set(body) == set(jobs.UNITS) and body["rotation"]["dino_wm"] == [1703, 1704, 1705] and "tabletop" not in body
    assert out
    assert jobs.pin_sources(tmp_path/"pin") == "written" and jobs.pin_sources(tmp_path/"pin") == "same"


# ---------------------------------------------------------------- collapse table
def _fake_run(root, unit, seed, cond, r=None, status="ok", failure=None, train_state="complete"):
    run = root/unit/f"seed{seed}"/cond
    train = run/"run"/"job"/"training"/cond
    train.mkdir(parents=True)
    (run/"run"/"job"/"job.json").write_text(json.dumps(dict(dataset=f"{unit}-mix")))
    if train_state == "complete":
        (train/"COMPLETE.json").write_text("{}")
    elif train_state == "failed":
        (train/"FAILED.json").write_text(json.dumps(failure))
    rep = dict(kind="action_check", split="validation", limit=None, condition=cond, seed=seed, status=status,
               job_dir=str(run), dataset=f"{unit}-mix", overall={} if r is None else {"relative_shift:swap": r})
    if failure:
        rep["failure"] = failure
    p = root/"action-check"/unit/f"seed{seed}"/f"{cond}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep))


def _refs(folder, units, low=None):
    for u in units:
        d = folder/f"{u}-validation"
        d.mkdir(parents=True)
        for row in (*col.REFERENCE_LINEAR, *col.REFERENCE_BLIND):
            v = (low if low is not None and row == "dmdS_r256" else 0.3) if row in col.REFERENCE_LINEAR else 0
            (d/f"{row}.json").write_text(json.dumps(dict(kind="action_check", condition=f"reference:{row}",
                                                         split="validation", limit=None, overall={"relative_shift:swap": v})))


def test_collapse_table_plans_replacements(tmp_path):
    m = tmp_path/"m"
    jobs.write_manifest(m, ("required",))
    man = m/"execution_manifest.json"
    root = tmp_path/"res"
    for u in jobs.UNITS:
        for s in jobs.SEEDS:
            _fake_run(root, u, s, "po_jepa_full", r=0.2)
            r = 0.001 if (u == "newton" and s == 1704) else 0.2
            if u == "rotation" and s == 1705:
                _fake_run(root, u, s, "matched_transformer", status="training_diverged", train_state="failed",
                          failure=dict(error_type="ValueError", error="loss not finite", completed_updates=12))
            else:
                _fake_run(root, u, s, "matched_transformer", r=r)
    refs = tmp_path/"refs"
    _refs(refs, jobs.UNITS)
    col.main(["--manifest", str(man), "--references", str(refs), "--require-clear"])
    out = tmp_path/"out"
    col.main(["--manifest", str(man), "--results", str(root), "--references", str(refs), "--output", str(out)])
    table = json.loads((out/"collapse.json").read_text())
    assert table["reserve"] == ["tf:newton:1706"] and not table["problems"]
    assert json.loads((out/"diverged.json").read_text()) == [["tf", "rotation", 1705]]
    assert json.loads((out/"excluded.json").read_text()) == {"rotation": ["tf"]}
    assert json.loads((out/"r_col.json").read_text())["newton"]["tf"]["1704"] == 0.001
    assert table["plans"]["tf:rotation"]["next_reserve"] is None
    with pytest.raises(SystemExit, match="--references is required"):
        col.main(["--manifest", str(man), "--results", str(root), "--require-complete"])
    col.main(["--manifest", str(man), "--results", str(root), "--references", str(refs), "--require-complete"])
    col.main(["--manifest", str(man), "--results", str(root), "--references", str(refs), "--require-reserve",
              "tf:newton:1706"])
    with pytest.raises(SystemExit, match="next replacement"):
        col.main(["--manifest", str(man), "--results", str(root), "--references", str(refs), "--require-reserve",
                  "tf:newton:1707"])
    # replacement 1706 trained but not yet checked: the gate refuses, the plan asks for its check
    (root/"newton"/"seed1706"/"matched_transformer").mkdir(parents=True)
    with pytest.raises(SystemExit, match="1706"):
        col.main(["--manifest", str(man), "--results", str(root), "--references", str(refs), "--require-complete"])


def test_collapse_reference_gate_and_bad_reports(tmp_path):
    m = tmp_path/"m"
    jobs.write_manifest(m, ("required",))
    man = str(m/"execution_manifest.json")
    refs = tmp_path/"refs"
    _refs(refs, jobs.UNITS, low=0.01)
    with pytest.raises(SystemExit, match="STOP"):
        col.main(["--manifest", man, "--references", str(refs), "--require-clear"])
    with pytest.raises(SystemExit, match="--references is required"):
        col.main(["--manifest", man, "--results", str(tmp_path), "--output", str(tmp_path/"o")])
    root = tmp_path/"res"
    _fake_run(root, "kinematics", 1703, "po_jepa_full", r=0.5, train_state="unfinished")
    runs, problems = col.collect(root, json.loads(Path(man).read_text()))
    k = [r for r in runs if r["unit"] == "kinematics" and r["seed"] == 1703 and r["arm"] == "lf_full"][0]
    assert k["status"] == col.UNDEFINED and any("only completed trainings count" in p for p in problems)


def test_collapse_plan_rules():
    P = col.plan
    assert P({1703: col.OK, 1704: col.OK, 1705: col.OK}, True)["conditional_seeds"] == [1703, 1704, 1705]
    assert P({1703: col.COLLAPSED, 1704: col.OK, 1705: col.OK}, True)["next_reserve"] == 1706
    assert P({1703: col.COLLAPSED, 1704: col.OK, 1705: col.OK}, False)["next_reserve"] is None
    assert P({1703: col.COLLAPSED, 1704: col.COLLAPSED, 1705: col.OK, 1706: col.OK}, True)["next_reserve"] == 1707
    assert P({1703: col.COLLAPSED, 1704: col.COLLAPSED, 1705: col.OK, 1706: col.COLLAPSED}, True)["next_reserve"] is None
    assert P({1703: col.COLLAPSED, 1704: col.COLLAPSED, 1705: col.COLLAPSED}, True)["next_reserve"] is None
    assert P({1703: col.DIVERGED, 1704: col.COLLAPSED, 1705: col.OK}, True)["next_reserve"] is None
    assert P({1703: col.COLLAPSED, 1704: col.OK, 1705: col.OK, 1706: col.OK}, True)["conditional_seeds"] == [1704, 1705, 1706]


LC_TOOLS = ("lc_generate_encode", "lc_check_hashes", "lc_train_eval", "lc_decide", "lc_plot")


@pytest.mark.parametrize("profile", ["formal", "smoke"])
def test_learning_curve_lines_pass_the_lc2_parsers(tmp_path, monkeypatch, profile):
    """Every lc-ref / lc line names only flags the LC2 tools accept (their own argparse, stopped right after parsing)."""
    import argparse
    lines = [c for st in ("lc-ref", "encode", "lc") for c, k in _commands(_run("--stage", st, "--draft", "--profile", profile))
             if "tools/lc_" in c]                         # pending lines too: P2-ENC-COUNT is about encode_v7, not these flags
    lines = [x for c in lines for x in c.split(" && ")]
    assert {shlex.split(c)[1].split("/")[-1][:-3] for c in lines} == set(LC_TOOLS)

    class Parsed(Exception):
        pass

    real = argparse.ArgumentParser.parse_args

    def parse(self, args=None, namespace=None):
        real(self, args, namespace)
        raise Parsed
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse)
    mods = {}
    for c in lines:
        argv = shlex.split(c)[1:]
        name = argv[0].split("/")[-1][:-3]
        if name not in mods:
            spec = importlib.util.spec_from_file_location(f"t_{name}", ROOT/"tools"/f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mods[name])
        with pytest.raises(Parsed):
            mods[name].main(argv[1:])


def test_learning_curve_trains_the_formal_lf_full_line():
    """The learning curve picks counts for the formal model, so lc_train_eval trains exactly the root of the table:
    same scale tier, structure, method pins and 32-tick context (LC2 keeps its own copy; this pins the two together)."""
    spec = importlib.util.spec_from_file_location("t_lc_train_eval", ROOT/"tools"/"lc_train_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def pairs(tokens):
        out, i = {}, 0
        while i < len(tokens):
            out[tokens[i]] = tokens[i+1]
            i += 2
        return out
    assert pairs(mod.arm_flags("lf_full", jobs.TIER)) == pairs(jobs.root_flags().split()+["--scene-context", str(jobs.CONTEXT)])


def test_report_bound_to_the_selected_attempt(tmp_path):
    """Codex STAGE1V3-1b P1 1-2: a report naming another root is refused; the newest resume decides; a failure summary
    must match FAILED.json in its error text and FAILED.json itself must be a divergence."""
    root = tmp_path/"res"
    _fake_run(root, "newton", 1703, "matched_transformer", r=0.2)
    rep_path = root/"action-check"/"newton"/"seed1703"/"matched_transformer.json"
    rep = json.loads(rep_path.read_text())
    run_dir = root/"newton"/"seed1703"/"matched_transformer"
    assert col.read_report(rep_path, "tf", "newton", 1703, run_dir)[2] == []
    other = tmp_path/"different-root"/"newton"/"seed1703"/"matched_transformer-resume9"
    rep["job_dir"] = str(other)
    rep_path.write_text(json.dumps(rep))
    r, _, bad = col.read_report(rep_path, "tf", "newton", 1703, run_dir)
    assert r is None and any("selected training attempt" in b for b in bad)
    # original FAILED, -resume1 COMPLETE: the resume decides
    fail = dict(error_type="ValueError", error="loss not finite", completed_updates=12)
    _fake_run(root, "newton", 1704, "matched_transformer", train_state="failed", failure=fail, status="training_diverged")
    res = root/"newton"/"seed1704"/"matched_transformer-resume1"
    (res/"run"/"job"/"training"/"matched_transformer").mkdir(parents=True)
    (res/"run"/"job"/"job.json").write_text(json.dumps(dict(dataset="newton-mix")))
    (res/"run"/"job"/"training"/"matched_transformer"/"COMPLETE.json").write_text("{}")
    state, train, chain = col.training_state(root/"newton"/"seed1704"/"matched_transformer", "matched_transformer")
    assert state == "complete" and res.resolve() in chain
    # divergence: error text must match FAILED.json, and FAILED.json must itself be a divergence
    _fake_run(root, "rotation", 1705, "matched_transformer", train_state="failed", status="training_diverged",
              failure=dict(error_type="ValueError", error="unrelated shape error", completed_updates=12))
    p5 = root/"action-check"/"rotation"/"seed1705"/"matched_transformer.json"
    rep5 = json.loads(p5.read_text())
    rep5["failure"] = fail
    p5.write_text(json.dumps(rep5))
    bad = col.read_report(p5, "tf", "rotation", 1705, root/"rotation"/"seed1705"/"matched_transformer")[2]
    assert any("does not match" in b for b in bad)


def test_contingency_record(tmp_path):
    m = tmp_path/"m"
    jobs.write_manifest(m, jobs.DEFAULT_BLOCKS)
    man = m/"execution_manifest.json"
    groups = jobs.contingency_groups(json.loads(man.read_text()))
    assert [r[1] for r in groups[0]] == [jobs.TT_SYSTEM]*6                        # tabletop first
    assert {(r[0], r[2]) for r in groups[1]} == {(a, s) for a in ("jepa_wm", "dino_wm") for s in (1704, 1705)}
    assert groups[1][0][1] == "kinematics" and not any(r[0] in ("lf_full", "tf") for g in groups[1:] for r in g)
    assert jobs.read_contingency(man) == frozenset()
    cut = jobs.write_contingency(man, 2)
    assert jobs.read_contingency(man) == frozenset(cut) and len(cut) == 6+4
    with pytest.raises(SystemExit, match="never undone"):
        jobs.write_contingency(man, 1)
    body = json.loads((m/"contingency.json").read_text())
    body["dropped"] = body["dropped"][:-1]
    (m/"contingency.json").write_text(json.dumps(body))
    with pytest.raises(SystemExit, match="first 2"):
        jobs.read_contingency(man)
    # a cut seed settles as a missing placeholder and gets no replacement
    st = {1703: col.OK, 1704: col.DROPPED, 1705: col.DROPPED}
    assert col.plan(st, True)["next_reserve"] is None and col.DROPPED in col.SETTLED


def test_generator_guards():
    """Codex STAGE1V3-1b: smoke never writes into formal roots; the formal table always holds the WM arms; every stage
    after pin checks the code pin and the manifest; DW reads its dataset folder; pack has its subcommand; producer and
    consumer lines sit in separate segments."""
    err = _run("--stage", "train", "--draft", "--profile", "smoke", "--results", "../results-stage1v3", ok=False)
    assert "smoke roots" in err
    assert "smoke roots" in _run("--stage", "train", "--draft", "--profile", "smoke", "--features",
                                 "../features-stage1v3/x-smoke", ok=False)
    assert "block wm" in _run("--stage", "encode", "--draft", "--blocks", "required", ok=False)
    for st in jobs.STAGES:
        if st in ("pin", "lc-next", "encode-final", "reference", "train", "collapse", "answer"):
            continue
        out = "\n".join(map(str, _run("--stage", st, "--draft")))
        assert "--pin-sources" in out and "--check-manifest" in out, st
    out = _run("--stage", "calibrate", "--draft")
    dw = [c for c, _ in _commands(out) if "--system double_well" in c]
    assert dw and all("--features-root ../features-stage1v3/vjepa21/double_well~" in c for c in dw)
    assert "python tools/pack_results.py pack " in "\n".join(map(str, _run("--stage", "pack", "--draft")))
    out = "\n".join(map(str, _run("--stage", "lc-ref", "--draft")))
    seg = out.split("S1V3-LCREF2")
    assert "make-reference" not in seg[0] and len(seg) == 6 and all(x.count("make-reference") == 1 for x in seg[1:])


# ---------------------------------------------------------------- Codex STAGE1V3-1c (A-G)
SHELL_OPERATORS = {"&&", "||", ";", "|", "&", ">", "<", ">>"}


@pytest.mark.parametrize("profile", ["formal", "smoke"])
def test_reference_merges_survive_the_runner(tmp_path, monkeypatch, profile):
    """C: every make-reference merge is its own segment and one command; after run_jobs.prepare (shlex.split/join) the
    command still parses with lc_check_hashes; no table line of any stage uses a shell operator."""
    import argparse
    rj, lch = _tool("run_jobs"), _tool("lc_check_hashes")
    lines = _run("--stage", "lc-ref", "--draft", "--profile", profile)
    merges = [(c, k) for c, k in _commands(lines) if "make-reference" in c]
    assert len(merges) == len(jobs.SYSTEMS)
    names = [x for x in lines if x.startswith("# ===== S1V3-LCREF2")]
    assert len(names) == len(jobs.SYSTEMS) == len(set(names))
    for x in names:                                   # exactly one command per merge segment
        i = lines.index(x)
        nxt = next((j for j in range(i+1, len(lines)) if lines[j].startswith("# =====")), len(lines))
        assert sum("make-reference" in y for y in lines[i+1:nxt]) == 1

    class Parsed(Exception):
        pass

    real = argparse.ArgumentParser.parse_args

    def parse(self, args=None, namespace=None):
        real(self, args, namespace)
        raise Parsed
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse)
    for cmd, _ in merges:
        ran, _ = rj.prepare(cmd, tmp_path)
        argv = shlex.split(ran)
        assert not SHELL_OPERATORS & set(argv), ran
        with pytest.raises(Parsed):
            lch.main(argv[argv.index("tools/lc_check_hashes.py")+1:])
    monkeypatch.undo()
    for st, table in _all_stages(tmp_path, profile).items():
        for cmd, _ in _commands(table):
            assert not SHELL_OPERATORS & set(shlex.split(cmd)), (st, cmd)


def test_tabletop_smoke_consumers_wait_for_a_subset(tmp_path):
    """D: the smoke tabletop calibration, check, trainings, transfers and summary wait for a run.py tabletop subset that
    matches the smoke encoder (the pairs=1 spec keeps 3600 ids); the formal tabletop lines stay ready."""
    smoke = [(c, k) for c, k in _commands(_run("--stage", "train", "--draft", "--profile", "smoke"))
             if "--system tabletop" in c or "/tabletop-" in c]
    assert len(smoke) == 2 + 3 + 12 + 1 and all("TT-SMOKE-SUBSET" in k for _, k in smoke)
    formal = [(c, k) for c, k in _commands(_run("--stage", "train", "--draft", "--lc-decisions", str(_decisions(tmp_path))))
              if "--system tabletop" in c or "/tabletop-" in c]
    assert formal and not any(k for _, k in formal)


def test_action_check_follows_the_selected_attempt(tmp_path, monkeypatch):
    """E: original attempt FAILED, -resume1 COMPLETE -> the generated action-check line (after run_jobs.prepare) checks
    -resume1, and a report of that attempt is accepted by the collapse table."""
    rj = _tool("run_jobs")
    res = tmp_path/"R"
    root = res/jobs.root_tag()
    fail = dict(error_type="ValueError", error="loss not finite", completed_updates=12)
    _fake_run(root, "newton", 1703, "matched_transformer", train_state="failed", failure=fail, status="training_diverged")
    run = root/"newton"/"seed1703"/"matched_transformer"
    resume = run.parent/"matched_transformer-resume1"
    (resume/"run"/"job"/"training"/"matched_transformer").mkdir(parents=True)
    (resume/"run"/"job"/"job.json").write_text(json.dumps(dict(dataset="newton-mix")))
    (resume/"run"/"job"/"training"/"matched_transformer"/"COMPLETE.json").write_text("{}")
    lines = _commands(_run("--stage", "collapse", "--draft", "--lc-decisions", str(_decisions(tmp_path)),
                           "--results", res.as_posix()))
    cmd = next(c for c, _ in lines if "newton/seed1703/matched_transformer " in c+" " and "--action-check" in c)
    ran, _ = rj.prepare(cmd, tmp_path)
    argv = shlex.split(ran)
    assert argv[1] == "tools/collapse_stage1_v3.py"
    seen = []

    class Done:
        returncode = 0

    monkeypatch.setattr(col.subprocess, "run", lambda c, **k: seen.append(c) or Done())
    with pytest.raises(SystemExit) as e:
        col.main(argv[2:])
    assert e.value.code == 0 and seen
    called = seen[0]
    assert called[1].endswith("action_check.py") and called[2] == "run"
    job = Path(called[called.index("--job")+1])
    assert job.resolve() == resume.resolve()
    assert called[called.index("--split")+1] == "validation" and "--output" in called
    rep_path = root/"action-check"/"newton"/"seed1703"/"matched_transformer.json"
    rep = json.loads(rep_path.read_text())
    rep.update(status="ok", job_dir=str(job), overall={"relative_shift:swap": 0.2})
    rep.pop("failure", None)
    rep_path.write_text(json.dumps(rep))
    r, _, bad = col.read_report(rep_path, "tf", "newton", 1703, run)
    assert bad == [] and r == 0.2
    with pytest.raises(SystemExit):                    # the wrapper picks --job itself
        col.action_check_argv(run, "tf", ["--job", str(run)])


def test_smoke_isolation_resolves_default_roots(monkeypatch, capsys):
    """F: a DEFAULT smoke root that resolves (link / junction) into a formal root is refused like an explicit one."""
    real = Path.resolve
    formal = {"features": real(Path(jobs.PROFILES["formal"].features)), "results": real(Path(jobs.PROFILES["formal"].results))}
    for which in ("features", "results"):
        alias = getattr(jobs.PROFILES["smoke"], which)

        def fake(self, strict=False, alias=alias, target=formal[which]):
            return target if self.as_posix() == alias else real(self, strict)
        monkeypatch.setattr(jobs.Path, "resolve", fake)
        with pytest.raises(SystemExit) as e:
            jobs.main(["--stage", "encode", "--profile", "smoke", "--draft"])
        assert e.value.code == 2 and "smoke roots" in capsys.readouterr().err
        monkeypatch.undo()


def _encode_v7_parse(lines, monkeypatch):
    """Every line passes the real encode_v7 parser (stopped right after parse_args)."""
    import argparse
    enc = _tool("encode_v7")

    class Parsed(Exception):
        pass
    real = argparse.ArgumentParser.parse_args

    def parse(self, args=None, namespace=None):
        ns = real(self, args, namespace)
        raise Parsed(ns)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse)
    out = []
    for c in lines:
        argv = shlex.split(c)
        monkeypatch.setattr(sys, "argv", argv[1:])
        with pytest.raises(Parsed) as e:
            enc.main()
        out.append(e.value.args[0])
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", real)
    return out


def _inventory(generator, knobs, n, counts):
    """In a clean process: the encode_v7 spec of --train-count n (datasets.apply_encode_prefix) and the ids the consumer
    run.py selects for counts (datasets.multi_scene_ids)."""
    code = ("import json,os,sys;sys.path.insert(0,'src');from po_jepa import datasets as d;"
            "s=d.apply_encode_prefix(int(sys.argv[1]));c=json.loads(sys.argv[2]);t=d.multi_scene_ids(s,c)[0];"
            "print(json.dumps(dict(train=list(s.split_range('train')),validation=list(s.split_range('validation')),"
            "test=list(s.split_range('test')),consumer=list(t))))")
    env = dict(_env(), PO_JEPA_DATASET=f"{generator}~{knobs}:2000")
    r = subprocess.run([sys.executable, "-B", "-c", code, str(n), json.dumps(counts)], env=env, capture_output=True,
                       text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_mixed_generator_lines_are_lifted(tmp_path, monkeypatch):
    """fix4 (P2-MIX-CALIB, P2-MIX-FINAL, P2-ENC-COUNT): the formal calibration of collisions / vibration names every scene
    key = 1600 and passes run.py; the encode-final lines of the mixed generators carry --train-count N =
    datasets.train_prefix_length(final counts), pass the encode_v7 parser, and N's inventory holds every id the consumer
    selects (equal and unequal counts), with the split table's per-scene validation / test lists."""
    from po_jepa import datasets
    cal = [(c, k) for c, k in _commands(_run("--stage", "calibrate")) if " run.py calibrate " in f" {c} "]
    assert len(cal) == len(jobs.UNITS) and not any(k for _, k in cal)
    for s in ("collisions", "vibration"):
        c = next(c for c, _ in cal if f"--physics-system {s} " in c)
        assert f"--scene-train-counts {jobs.counts_flag({k: 1600 for k in jobs.system_scenes(s)})}" in c
    _check_run_py(_tool_run(), [c for c, _ in cal], tmp_path, monkeypatch)
    keys = jobs.system_scenes("collisions")
    m3 = [k for k in keys if k.startswith("unequal_collisions/")]
    for profile, counts in (("formal", None), ("formal", {m3[0]: 800}), ("smoke", None)):
        d = _decisions(tmp_path, counts=counts)
        fin = [c for c, k in _commands(_run("--stage", "encode-final", "--profile", profile, "--lc-decisions", str(d)))
               if "encode_v7.py" in c]
        assert fin
        parsed = _encode_v7_parse(fin, monkeypatch)
        for c, ns in zip(fin, parsed):
            if not jobs.mixed(ns.system):
                continue
            final = jobs.read_counts(d, jobs.PROFILES[profile])
            per = {k: n for u in jobs.SYSTEMS for k, n in final[u].items() if k.split("/")[0] == ns.system}
            assert ns.train_count == datasets.train_prefix_length(ns.system, per), c
            assert ns.splits == "train,validation,test"
            assert (ns.eval_count == 10) == (profile == "smoke")
            if profile == "formal" and "finalize" in c:
                inv = _inventory(ns.system, ns.variant, ns.train_count, per)
                table = datasets.scene_table()[ns.system]
                assert set(inv["consumer"]) <= set(inv["train"]) and len(inv["consumer"]) == sum(per.values())
                for split in ("validation", "test"):
                    assert sorted(inv[split]) == sorted(t for r in table.values() for t in r[split])
                    assert all(len(r[split]) == 200 for r in table.values())


def test_counts_above_the_split_table_wait_for_p2(tmp_path):
    """fix4: a mixed-generator scene above 1600 has no ids in the P2 split table: PENDING[P2-MIX-EXT] (train, encode-final,
    lc-next), refused without --draft; one-scene generators above 1600 are ready."""
    keys = jobs.system_scenes("collisions")
    m3 = next(k for k in keys if k.startswith("unequal_collisions/"))
    one = next(k for k in keys if "/" not in k)
    d = _decisions(tmp_path, counts={m3: 3200, one: 3200})
    fin = [(c, k) for c, k in _commands(_run("--stage", "encode-final", "--draft", "--lc-decisions", str(d)))
           if "encode_v7.py" in c]
    assert all(("P2-MIX-EXT" in k) == ("--system unequal_collisions" in c) for c, k in fin)
    assert any(f"--system {one} " in c and "--train-count 3200" in c and not k for c, k in fin)
    assert "P2-MIX-EXT" in _run("--stage", "encode-final", "--lc-decisions", str(d), ok=False)
    tr = [k for c, k in _commands(_run("--stage", "train", "--draft", "--lc-decisions", str(d)))
          if "--physics-system collisions" in c]
    assert tr and all("P2-MIX-EXT" in k for k in tr)


def test_reserve_and_heldout_lines_pass_the_real_parsers(tmp_path, monkeypatch):
    """fix4 (P2-RESERVE, P2-ENC-COUNT): replacement trainings with 1706 / 1707 pass run.py; every ready encode_v7 line of
    stage encode (held-out sets with --eval-count in the smoke profile) passes the encode_v7 parser."""
    lines = _commands(_run("--stage", "train", "--draft", "--lc-decisions", str(_decisions(tmp_path)), "--reserve",
                           "tf:newton:1706"))
    runs = [c for c, k in lines if " run.py run " in f" {c} " and not k]
    assert len(runs) == 1 and "--seed 1706" in runs[0]
    _check_run_py(_tool_run(), runs, tmp_path, monkeypatch)
    for profile in ("formal", "smoke"):
        enc = [c for c, k in _commands(_run("--stage", "encode", "--draft", "--profile", profile))
               if "encode_v7.py" in c and not k]
        assert enc and not any("--eval-ids-per-scene" in c for c in enc)
        parsed = _encode_v7_parse(enc, monkeypatch)
        assert all((ns.eval_count == 10) == (profile == "smoke") for ns in parsed)

def test_smoke_pack_waits_for_the_tabletop_summary():
    """fix3 P2-1: the smoke pack reads the blocked tabletop summary, so it is PENDING[TT-SMOKE-SUBSET]; without --draft the
    smoke table is refused with empty stdout; the formal pack stays ready."""
    r = subprocess.run([sys.executable, "-B", str(ROOT/"tools/make_stage1_v3_jobs.py"), "--stage", "pack", "--profile",
                        "smoke"], env=_env(), capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and r.stdout == "" and "TT-SMOKE-SUBSET" in r.stderr
    pack = [(c, k) for c, k in _commands(_run("--stage", "pack", "--profile", "smoke", "--draft")) if "pack_results.py" in c]
    assert len(pack) == 1 and "/tabletop-" in pack[0][0] and pack[0][1] == {"TT-SMOKE-SUBSET"}
    formal = [(c, k) for c, k in _commands(_run("--stage", "pack")) if "pack_results.py" in c]
    assert len(formal) == 1 and "/tabletop-" in formal[0][0] and not formal[0][1]


def test_action_check_wrapper_refuses_every_job_spelling(tmp_path):
    """fix3 P3-1: --job, --job=..., and the argparse abbreviations --j / --jo (with or without '=') are refused after '--';
    other options pass through."""
    run = tmp_path/"newton"/"seed1703"/"matched_transformer"
    run.mkdir(parents=True)
    for bad in (["--job", "x"], ["--job=x"], ["--jo=x"], ["--jo", "x"], ["--j", "x"], ["--j=x"]):
        with pytest.raises(SystemExit):
            col.action_check_argv(run, "tf", ["--split", "validation", *bad])
    argv = col.action_check_argv(run, "tf", ["--split", "validation", "--output", "o.json"])
    assert argv.count("--job") == 1 and not any(col.guards_job(x) for x in argv[argv.index("--job")+2:])
    assert not col.guards_job("--json") and not col.guards_job("-j") and not col.guards_job("--")


def test_segment_doc_states_the_finalize_inventory_rule():
    """fix3 P2-2: the P2 contract names the finalize inventory rule: N = generator-prefix length, the report keeps the
    whole prefix (superset), consumers resolve the per-scene subset with resolve_train_ids, multi_scene_ids.json's
    1600/200/200 lists, one N resolver (lc_generate_encode), no fallback to the registry 2000."""
    doc = (ROOT/"docs"/"segments"/"STAGE1_V3.md").read_text(encoding="utf-8")
    section = doc.split("## Lifted after the P2 merge")[1].split("\n## ")[0]
    rule = section.split("Finalize inventory rule")[1]
    for phrase in ("generator-prefix length", "superset", "configs/splits/multi_scene_ids.json",
                   "1600 training / 200 validation / 200 test per scene", "datasets.train_prefix_length",
                   "learning_curve_io.encode_train_count", "a raw max per-scene count is not a valid N",
                   "exactly the per-scene lists of the split table", "learning_curve_io.resolve_validation_ids",
                   "no fallback to the registry 2000"):
        assert phrase in " ".join(rule.split()), phrase


def test_segment_doc_matches_the_code():
    """G: the segment doc names exactly the generator's PENDING keys and the smoke profile's counts."""
    import re
    doc = (ROOT/"docs"/"segments"/"STAGE1_V3.md").read_text(encoding="utf-8")
    section = doc.split("## Interfaces not merged")[1].split("\n## ")[0]
    keys = set(re.findall(r"`([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*)`", section))
    assert keys == set(jobs.PENDING)
    s = jobs.PROFILES["smoke"]
    assert f"{s.train_count} training ids per scene" in doc and f"--smoke-eval-count {s.eval_ids}" in doc
    assert "P2-SMOKE-ENC" not in doc and "all verified and fixed" not in doc


# ---------------------------------------------------------------- Codex STAGE1V3-fix4 P2-1 / P2-2 / P2-3 ----
def _lc_layout(profile):
    from po_jepa import learning_curve as lcm
    return lcm.load_layout(jobs.lc_layout_file(jobs.PROFILES[profile]))


def _lc_next_decisions(tmp_path, profile, runs=None):
    """Incomplete decisions for every system: two add runs raising different scenes to 200 %, the first scene again at
    400 % (a later round) and one confirmation run, all valid under LC2's validate_run_spec for the profile's layout."""
    base = _lc_layout(profile).base_train
    d = tmp_path/f"lc-next-{profile}"
    d.mkdir(exist_ok=True)
    for s in jobs.SYSTEMS:
        keys = jobs.system_scenes(s)
        add = lambda k, m: dict(role="add", seed=2703, scene_train_counts={x: m*base if x == k else base for x in keys})
        nxt = runs(keys, base) if runs else [add(keys[0], 2), add(keys[1], 2), add(keys[0], 4),
                                             dict(role="confirm", seed=2703, scene_train_counts={x: 2*base for x in keys})]
        body = dict(format="lc-decision/1", complete=False, final_counts={k: base for k in keys}, next_runs=nxt)
        (d/f"lc_decision_{s}.json").write_text(json.dumps(body))
    return d


def _lc_train_lines(tmp_path, profile):
    d = _lc_next_decisions(tmp_path, profile)
    lc = [c for c, _ in _commands(_run("--stage", "lc", "--draft", "--profile", profile)) if "lc_train_eval.py" in c]
    nxt = [c for c, _ in _commands(_run("--stage", "lc-next", "--draft", "--profile", profile, "--lc-decisions", str(d)))
           if "lc_train_eval.py" in c]
    assert lc and len(nxt) == 4*len(jobs.SYSTEMS)
    return lc, nxt


@pytest.mark.parametrize("profile", ["formal", "smoke"])
def test_lc_train_lines_pass_the_lc2_run_checks(tmp_path, monkeypatch, profile):
    """P2-1 / P2-2: every stage lc and lc-next line of lc_train_eval passes the real LC2 entry (argparse, counts and role,
    validate_run_spec, run_config against the layout, new --out) and reaches the cache resolution, stubbed here."""
    lc, nxt = _lc_train_lines(tmp_path, profile)
    mod = _tool("lc_train_eval")

    class Reached(Exception):
        pass

    def stop(args, layout, counts):
        raise Reached
    monkeypatch.setattr(mod, "resolve", stop)
    monkeypatch.chdir(ROOT)
    for c in lc+nxt:
        with pytest.raises(Reached):
            mod.main(shlex.split(c)[2:])
    for c in nxt:
        assert shlex.split(c)[shlex.split(c).index("--role")+1] in ("add", "confirm")
    cfg = _lc_layout(profile).run_config
    for c in lc+nxt:
        argv = shlex.split(c)
        if profile == "smoke":           # the smoke layout's run_config (1m / 500) is taken as lc_train_eval's default
            assert not {"--arm", "--scale", "--updates"} & set(argv)
        else:
            assert {k: argv[argv.index(f"--{k}")+1] for k in cfg} == {k: str(v) for k, v in cfg.items()}


@pytest.mark.parametrize("profile", ["formal", "smoke"])
def test_lc_next_out_dirs_are_unique(tmp_path, profile):
    """P2-3: each decided run writes its own --out (two adds of one system, the same scene at 200 % then 400 %, a
    confirmation run), and none collides with a round-1 directory."""
    lc, nxt = _lc_train_lines(tmp_path, profile)
    outs = [shlex.split(c)[shlex.split(c).index("--out")+1] for c in lc+nxt]
    assert len(set(outs)) == len(outs)
    newton = [o for c, o in zip(lc+nxt, outs) if "--system newton " in c and "--role add" in c]
    assert len(newton) == 3 and all("/" not in o.rsplit("/learning-curve/newton/", 1)[1] for o in newton)


def test_lc_next_refuses_bad_decisions(tmp_path):
    """P2-2 / P2-3: a role LC2 does not accept, a run outside LC2's rules or the same run twice stops the generator."""
    def bad(runs, msg):
        d = _lc_next_decisions(tmp_path, "formal", runs)
        assert msg in _run("--stage", "lc-next", "--draft", "--lc-decisions", str(d), ok=False)
    add = lambda keys, b: dict(role="add", seed=2703, scene_train_counts={k: 2*b if k == keys[0] else b for k in keys})
    bad(lambda keys, b: [dict(add(keys, b), role="double")], "role must be one of")
    bad(lambda keys, b: [dict(role="add", seed=2703, scene_train_counts={k: 2*b for k in keys})], "an add run")
    bad(lambda keys, b: [dict(add(keys, b), seed=2704)], "an add run")
    bad(lambda keys, b: [add(keys, b), add(keys, b)], "same run")

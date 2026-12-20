# Scale ladder: run package (simulation scenes, `--scale` tiers)

Self-contained instructions for running the PO-JEPA scale ladder on a Linux machine with RTX PRO 6000 cards. Written 2026-12-04. Times, memory and disk marked *(est.)* are estimates, not measurements. One "GPU-hour" = one hour of one RTX PRO 6000.

## 1. What runs and why

The question: does our model (PO-JEPA) gain on a plain Transformer of the same size when both are made larger, and where does the gain stop? Each tier trains two models on the same data, with the same updates and evaluation:

- `po_jepa_full`: the current main structure (16 graph modes + kept complement `K16c`, read-in/read-out inverse `b`, bounded expansion `be` with the cross-token painter). Most added parameters go into the painter (the network that paints the predicted latent state back into the 1,408-dimensional V-JEPA 2 features).
- `matched_transformer`: a standard Transformer predictor whose depth and width follow the painter; its feed-forward width is picked from three preregistered candidates by the usual rule (smallest parameter difference, which must be under 1%).
- `po_jepa_no_consistency` (tier `1m` only, one line per scene, added 2026-12-04 20:06 UTC by Jerry): the same model as `po_jepa_full` trained without the two consistency losses, same calibration file and result folder. It is a control: if `po_jepa_full` loses to the Transformer, it shows whether the consistency losses (which now act mostly on the painter) are what holds it back. The Transformer has no consistency loss.

Fixed for every line: seed 1703, 2,000 trajectories per scene, **20,000 updates with microbatch 32** (16× the windows of the earlier 10,000-update schedule; warm-up, decay, validation interval, early check and early stopping all stretched ×2, learning rate and gradient clipping unchanged). Scenes: `van_der_pol` and `double_well` now; `advection_diffusion` later, only when Jerry asks.

Parameter counts, computed from the code (`python tools/scale_table.py --english`; tests check this table against the code):

<!-- scale_table:begin -->
| Tier | Ours (PO) total | dynamics / read-in / read-out bias / painter | painter share | latent width | painter width×layers (heads, ff) | same-scale TF width×layers (heads, ff) | TF total | difference |
|---|---|---|---|---|---|---|---|---|
| base | 228,165 | 45,923 / 90,240 / 1,408 / 90,594 | 39.7% | 64 | 32×4 (4, 80) | 64×1 (4, 224) | 228,064 | 0.04% |
| 1m | 1,037,661 | 45,923 / 90,240 / 1,408 / 900,090 | 86.7% | 64 | 120×4 (4, 480) | 120×4 (4, 480) | 1,037,848 | 0.02% |
| 3m | 3,143,973 | 45,923 / 90,240 / 1,408 / 3,006,402 | 95.6% | 64 | 192×6 (6, 768) | 192×6 (6, 736) | 3,139,072 | 0.16% |
| 10m | 10,032,069 | 181,955 / 180,480 / 1,408 / 9,668,226 | 96.4% | 128 | 384×5 (12, 1536) | 384×5 (12, 1552) | 10,020,048 | 0.12% |
| 30m | 30,459,525 | 724,355 / 360,960 / 1,408 / 29,372,802 | 96.4% | 256 | 576×7 (18, 2304) | 576×7 (18, 2416) | 30,454,160 | 0.02% |
| 100m | 101,605,989 | 2,890,499 / 721,920 / 1,408 / 97,992,162 | 96.4% | 512 | 992×8 (31, 3968) | 992×8 (31, 4232) | 101,569,440 | 0.04% |
<!-- scale_table:end -->

`base` is the current small-validation size and is not part of the ladder. The configuration of every tier is `po-jepa-full/configs/train/scale.yaml`.

Per tier: 2 calibrations, 1 check, 4 trainings (2 scenes × 2 models), 2 `identity` evaluations (one per scene: "copy the start frame", no training, minutes; added 2026-12-05), 2 summaries (the v7 tables and the ladder score of §1b); tier `1m` has 2 more trainings (the no-consistency control on both scenes), 6 in all. Early stopping can end a training at update 10,000 at the earliest (when the best validation was 4 or more validations earlier). In all: **18 trainings** for the 4 tiers on two scenes.

| | GPU time *(est.)*, not measured |
|---|---|
| One 30m or 10m `po_jepa_full` training alone on a card | 15–25 hours |
| All 16 main trainings (VdP + DW) | 140–200 GPU-hours |
| The 2 `1m` no-consistency controls | about 5–15 GPU-hours more *(est.)* |
| Wall clock on 4 cards with several jobs per card | about 1 day |
| Wall clock on 2 cards | about 2–3 days |
| `advection_diffusion` later (8 more trainings) | about half of the above |

Step 4 measures the real speed of each tier; please send its numbers before starting the long runs if they are far from this table.

## 1b. How the results will be read (fixed in advance, decided 2026-12-04)

Written down before any result exists, so the reading cannot be adjusted to the outcome. Nothing here changes what runs.

**The score these rules use** (made explicit 2026-12-04, DATA8K1-fix1, Codex F2; the same score the project has reported so far): on the test split, grid 16, direct prediction, for each training duration T ∈ {1, 2, 4, 8} cycles separately, gain_T = 1 − mean(`future_jepa_distance`) / mean(d(Z, Z*)), where d(Z, Z*) is the same distance for "copy the start frame" on the same windows; the score is the mean of the four gain_T, in percent. "Points" are percentage points of that score, and "under 2 points" means |difference| < 2.0. The held-out durations 3 and 12 and the other grids are not part of it, so the `summarize_v7` tables (which pool all point rows) are not what these rules read.

**This is the one main statistic of the ladder** (fixed 2026-12-05 before any ladder result, Jerry, from Codex AUDIT1 #14/#17/#21). Precisely: the windows W_T are all registered test windows of grid 16 and duration T (each window weight 1); gain_T = 1 − (mean over W_T of the model's `future_jepa_distance`) / (mean over W_T of the same distance for `identity`), a ratio of means, not a mean of ratios; score = 100 × (gain_1 + gain_2 + gain_4 + gain_8) / 4; the 2-point rule is applied to the unrounded difference. The denominator comes from the `identity` condition ("prediction = start frame", no parameters, no training), which every tier now evaluates once per scene in its own result folder. `tools/summarize_ladder.py` computes the score directly from the stored evaluation rows (section `S<tier>-E` writes `score-<scenes>/LADDER_SCORE.md` and `ladder_score.json` in the tier's result folder), together with ours − TF and the `1m` no-consistency − full, per duration and averaged. A cell gets no score (and the reason is listed) when its evaluation rows are incomplete or carry another condition or seed, when its registered queries are not exactly the formal test set (every test trajectory, its registered start ticks, all durations and grids, as `evaluation.build_index` gives them), when it is not on the ladder's data and update budget, when it and `identity` were registered with different windows, when any window read different feature files, or when a distance is missing, negative or the `identity` mean is not above zero; nothing is scored on a subset of windows and nothing is patched with a small constant. One bad cell does not stop the others. Every other number (held-out durations and grids, stitched predictions, physical read-outs) is a secondary measure. **Single seed and a fixed number of updates per tier: the score only chooses tiers (where the gain stops); it is not a confirmatory result.** Wins and losses are decided by the formal training with 3 seeds.

**Multi-step rollout score, reported next to the main score** (added 2026-12-13, LROLL; consistency-method audit §3.3). A parallel measure, not a replacement: the main score, its admission and the rules below are unchanged and still read only the main score. Same windows W_T, same `identity` denominator (mean `future_jepa_distance` of `identity`), only the numerator changes to the already-stored `rollout_future_jepa_distance` (T steps of one control cycle, each starting from the model's own prediction, no intermediate truth): rollout_gain_T = 1 − mean_{W_T} d_roll(model) / mean_{W_T} d(identity), rollout score = 100 × mean of the four rollout_gain_T. `identity` predicts the start frame either way, so its rollout distance equals its direct distance; where its rows carry both they are checked window by window. At T = 1 the rollout is one step on the canonical controls, while direct prediction feeds the controls split at T/2: bitwise identical for PO-JEPA; for TF they can differ (DW ladder 1m and 3m: 0.1 to 0.2 points; the two feeding modes of LEVAL). The same two comparisons and the same 2-point wording are reported for the rollout score, as description only. A cell whose rollout distance is missing or invalid loses only its rollout score (listed under `rollout_problems`); its main score is still given. The main score measures direct prediction at durations that are supervised directly and does not fully reflect how predictions compose over several steps; the rollout score describes autoregressive prediction quality. Whether the consistency terms improve direct or rollout prediction is for the control arms to show (they share parameters with the JEPA loss, so they can help or hurt either).

- **Under 2 points, no winner.** With one seed, if |ours − TF| (the mean over the four prediction durations) is below 2 points, the tier is recorded as "not distinguishable", not as a win or a loss. Seed-to-seed spread of about 2 points was measured on the prototypes; the formal training with 3 seeds decides wins and losses, the ladder only looks for where the gain stops.
- **Still rising, no saturation.** If a model's best validation is its last one and the last 4 validations were still improving, that tier is recorded as "not trained enough" and is not used to call saturation.
- **Diverged or flat, not saturation.** A training that diverges or whose validation score barely moves is recorded as a learning-rate problem, not as saturation or a loss. It is rerun once at one third of the learning rate (1e-3 / 3); that rerun comes as a separate job file from Jerry and is not part of this package. The rerun divides the whole schedule by 3 (peak, floor and warm-up alike, same calibration file) with `run.py --lr-divisor 3`; its job file is `tools/make_small_validation_jobs.py --stage scale-lr` and its results go to new folders ending in `-lr3` (`docs/segments/LRDIV.md`).
- **Difference over training, from the existing records.** For every tier, ours − TF is also read against the update count from the validation records both models already write every 1,000 updates (`report.json`), with no extra training. If the sign changes with the number of updates, the result is written as "depends on training amount", and the formal training then uses at least the ladder's training amount.

- **The no-consistency control (tier `1m`).** `po_jepa_no_consistency` − `po_jepa_full` is read with the same 2-point rule. If the full model loses to the Transformer by 2 points or more and the control is 2 points or more better than the full model, the result is written as "the consistency losses hold the model back at this size", not as a limit of the structure; if the control is not better, the loss stays a loss of the structure. With one seed and one tier this is an indication for the formal training, not a conclusion.
- **Consistency too strong.** The weights of the two consistency losses are calibrated once, early, when the painter is still near zero. For every `po_jepa_full` line, the median of the measured consistency share after the warm-up (`consistency_monitor.median_share` in `report.json`, per term: weighted consistency gradient / JEPA gradient) is compared with the calibration target (`consistency_monitor.rho`). A median above 3 × rho for either term is recorded as "consistency too strong" and read together with the no-consistency control; the existing early check only catches "too weak".
- **Beyond the training durations, only stitched predictions.** Training durations go up to 8 cycles. The painter takes the duration τ as an input and its gates are 1 − exp(−rτ), so a direct prediction past 8 cycles extrapolates in τ. For models with the painter, results past 8 cycles are reported only as stitched (segmented) predictions; direct predictions past 8 cycles are marked "extrapolation" and not used in comparisons.

This is why step 6 sends back the full result folders (validation records included) and why the checkpoints stay on disk.

## 2. Which machine runs what

The tiers are independent: each has its own job file, calibration files and result folder, so they can run on different machines.

- **Split by scene, not by tier (sent 2026-12-04): the advisor's 2 cards run all four tiers on `van_der_pol`, the other machine's 2 cards all four tiers on `double_well`** (job files with `--scenes <scene>`: 5 commands per tier, 6 for `1m` in the job files that were sent; 7 and 8 since 2026-12-05 with the `identity` line and the score, §5c). Every tier of one scene then runs on one machine and one environment, so the trend over tiers is not mixed with machine differences, and the two machines carry about the same load (9 trainings each, about 70–120 GPU-hours *(est.)*). The two task sheets that were sent (project folder `task-sheets/2026-12-04_scale-ladder_for-advisor.md` and `..._for-GPU.md`) are this runbook with that split, at commit `95ccb7c`.
- With only one machine of 2 cards: run all four, largest first (`30m`, `10m`, `3m`, `1m`).
- A scene/tier pair (both its models) must stay on one machine and one environment, so the comparison inside it is fair; the data-amount control of §8 runs on the machine that ran its scene.

## 3. Environment, code and features (once per machine)

**Environment** (the run entry points refuse other versions unless portable mode is on, see below):

```bash
conda create -n pojepa python=3.12 -y && conda activate pojepa
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install numpy==2.4.3 PyYAML==6.0.3 scipy==1.16.3
python -c "import sys, torch; print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
# expected: 3.12.x 2.11.0+cu130 13.0 NVIDIA RTX PRO 6000 ...
```

If the machine cannot use exactly these versions, or the card is not an RTX 4090 / RTX PRO 6000 / A100, add `export PO_JEPA_PORTABLE=1` to the shell before every command below (needs ≥ 24 GB per card; the relaxed checks are listed in `po-jepa-full/README.md`, section "在别的集群上跑"). It changes no model, loss or evaluation; results are then not bit-identical to other machines, which is fine as long as both models of a tier run on the same machine.

**Code** (one work folder; every path below is relative to it):

```bash
WORK=/absolute/path/to/a/work/folder        # needs ~200 GB free (est.): features ~96 GB + results
cd $WORK
git clone -b full-model https://github.com/ruishenphys/POJEPA.git full-model
cd full-model && git log -1 --oneline       # must be the commit Jerry sends (the scale-ladder merge) or later
```

Do not `git pull` in this clone while any of its jobs is still running or has to resume: the run entry points check the source manifest and stop with `delivery source changed` if the code changed under them.

**Features** `$WORK/features-v7/<scene>-2000/` for `van_der_pol` and `double_well` (frozen V-JEPA 2 ViT-g features of the rendered scenes, float16, about 48 GB per scene *(est.)*). Either:

- (a) **copy** them from a machine that already has them (Jerry arranges this), keeping the folder names; or
- (b) **encode** them here. This needs the upstream V-JEPA 2 code at commit `204698b45b3712590f06245fbfba32d3be539812` in `$WORK/vjepa2/` and the encoder checkpoint `$WORK/checkpoints/vjepa2-vitg-fpc64-256.pth` (SHA-256 `67129f011434e605d894e69f2c8e13d9db118deabe59d54bf6e0fa62c2c5cb8e`; check it with `sha256sum`). Then, per scene (the encoder time is not measured; a few GPU-hours per scene *(est.)*):

```bash
cd $WORK/full-model/po-jepa-full
ENC="--upstream-root ../../vjepa2 --checkpoint ../../checkpoints/vjepa2-vitg-fpc64-256.pth"
for s in van_der_pol double_well; do
  python tools/encode_v7.py encode --system $s --trajectories 2000 $ENC --output ../../features-v7/$s-2000 --device cuda:0 --shard 0/1
  python tools/encode_v7.py finalize --system $s --trajectories 2000 --output ../../features-v7/$s-2000
done
```

(With 2 cards, run `--shard 0/2` with `--device cuda:0` and `--shard 1/2` with `--device cuda:1` at the same time, then `finalize` once.)

## 4. Job files, calibration and the speed test

```bash
cd $WORK/full-model/po-jepa-full
for t in 30m 10m 3m 1m; do                   # machine A: 30m 10m; machine B: 3m 1m
  python tools/make_small_validation_jobs.py --stage scale-ladder --scales $t > jobs-scale-$t.txt
  grep -c '^python' jobs-scale-$t.txt        # must print 11 (13 for 1m: two no-consistency controls); with --scenes <one scene>: 7 (8 for 1m)
done
python tools/run_jobs.py jobs-scale-30m.txt --gpus 0,1 --only S30m-C,S30m-C2   # calibration (300 updates + 32 gradient batches per scene), then the check: ~10–60 min (est.)
python tools/run_jobs.py jobs-scale-10m.txt --gpus 0,1 --only S10m-C,S10m-C2   # same for each tier this machine runs
```

A failure in a `-C` or `-C2` section stops that file: send its log (`$WORK/logs-addon/jobs-scale-<tier>/`) before going on.

The `-C2` check of clones at `95ccb7c` (and any commit before the fix of 2026-12-06) always stops after a few seconds with `resource check requires exactly 100 updates of four windows`: it still expected the 4 windows per update of the old schedules, the 20,000-update schedule uses 32. Those clones skip `-C2` as the note of 2026-12-06 says (calibrations stay valid; step 5 with `--only S<tier>-D,S<tier>-E`). Job files made from a commit with the fix run the check with the schedule's 32 windows per update.

**Speed test** (one per tier this machine runs; ~20–60 minutes each *(est.)*). It starts copies of the tier's `double_well` `po_jepa_full` training in a scratch folder: first 1 copy per card, then N copies per card, stops each group at a fixed update, and compares speed and bit-identity. Nothing outside the scratch folder is written.

```bash
python tools/parallel_test.py run jobs-scale-30m.txt --match ' --system double_well ' --match ' --condition po_jepa_full ' \
    --dir ../../tmp-parallel-30m --gpus 0,1 --per-gpu 2 --stop-step 220 --compare-through 200 --timed-from 100 --timeout-minutes 120
python tools/parallel_test.py run jobs-scale-1m.txt --match ' --system double_well ' --match ' --condition po_jepa_full ' \
    --dir ../../tmp-parallel-1m --gpus 0,1 --per-gpu 4 --timeout-minutes 90
```

(For `10m` use the `30m` line with `10m` and `--per-gpu 2`; for `3m` the `1m` line with `3m` and `--per-gpu 3`.) The last printed line decides:

- `RESULT: PARALLEL OK -> use --per-gpu N`: use that N for this tier in step 5.
- `RESULT: ONE JOB PER CARD -> use --per-gpu 1`: use 1.
- `RESULT: TEST FAILED -> ...` or `CUDA out of memory`: do not start that tier; send the output and `tmp-parallel-<tier>/*.log`.

Hours of training updates for one training alone ≈ (seconds the solo copy took between `--timed-from` and `--stop-step`) / (number of those updates) × 20,000 / 3,600. This is a lower bound: the timed window is still in the learning-rate warm-up and contains no validation, while the real run validates every 1,000 updates (20 times) and evaluates after training (both not measured here). Please send the printed lines (also in `tmp-parallel-<tier>/report.txt`). If a run stops with Ctrl-C or the terminal closes, `python tools/parallel_test.py stop --dir ../../tmp-parallel-<tier>` stops the copies it left.

## 5. Run

One terminal (e.g. `tmux`) per tier; finished commands are skipped, so the same line also resumes after an interruption:

```bash
cd $WORK/full-model/po-jepa-full
python tools/run_jobs.py jobs-scale-30m.txt --gpus 0,1 --per-gpu 2      # N from step 4
python tools/run_jobs.py jobs-scale-10m.txt --gpus 0,1 --per-gpu 2      # may run at the same time as 30m if memory allows
```

Two tiers sharing the same cards add up: keep (jobs per card of tier 1) + (jobs per card of tier 2) within what step 4 allowed, and watch `nvidia-smi` for memory. If a job later fails in evaluation with `CUDA out of memory`, rerun the same line with `--per-gpu 1` (finished commands are skipped, unfinished trainings continue).

**`gradients ... non-finite` means the model diverged.** That is a result, not a hardware fault: do not rerun it, note the line and update, the other jobs go on. The summary section (`-E`) runs at the end; its `SUMMARY.md` lists the other v7 conditions (no_consistency, AC) as missing, which is expected here. The second line of `-E` writes the ladder score (`score-<scenes>/LADDER_SCORE.md`, §1b).

Short status at any time (reads files only, a few KB):

```bash
python tools/run_status.py ../../results-scale-ladder/dyadic-invb-K16c-be-paint-s30m --trace --output status-scale-30m.md
```

## 5b. Two short evaluations of the trained PO-JEPA models (after step 5)

Evaluation only, under 2 GPU-hours per machine *(est.)*. For each `po_jepa_full` (and the `1m` no-consistency control): `tools/state_ablation.py` re-reads the same forward pass with parts of the readout switched off (how much of the score comes from the dynamics state and how much goes through the painter); `tools/readin_subspace.py` measures how much of the real feature change lies in the subspace the painter cannot write. Descriptive, no acceptance rule.

```bash
cd $WORK/full-model/po-jepa-full                     # the ladder clone (full-model-ladder in the task sheets)
S=van_der_pol; F=../../features-v7/$S-2000; R=../../results-scale-ladder      # the scene this machine runs
for t in 30m 10m 3m 1m; do
  for c in po_jepa_full $( [ $t = 1m ] && echo po_jepa_no_consistency ); do
    J=$R/dyadic-invb-K16c-be-paint-s$t/$S/seed1703/$c
    python tools/state_ablation.py --job $J --features $F --split test --device cuda:0 --output $R/extra-evals/state_ablation/s$t/$S/$c.json
    python tools/readin_subspace.py --job $J --features $F --device cpu --output $R/extra-evals/readin_subspace/s$t/$S/$c.json
  done
done
```

## 5c. Machines that started the ladder before 2026-12-05: add the `identity` evaluations and the score

Job files made before 2026-12-05 have no `identity` line, and their code refuses `identity` at a `--scale` tier. Do **not** pull the ladder clone. Make a second clone in the same work folder (its relative paths `../../results-scale-ladder` and `../../features-v7` point to the same folders), copy each tier's calibration file into it, and run the add-on file. It trains nothing, reads no training result, takes minutes per line *(est.)*, and may run while the ladder is still training (one GPU slot):

```bash
cd $WORK
LADDER=$WORK/full-model/po-jepa-full                          # the ladder clone (full-model-ladder in the task sheets)
git clone -b full-model https://github.com/ruishenphys/POJEPA.git full-model-identity
cd full-model-identity && git checkout <commit Jerry sends> && cd po-jepa-full
S=van_der_pol                                                  # the scene this machine runs
for t in 30m 10m 3m 1m; do
  CAL=$S-2000-u20000~dyadic~K16c~invb~be~paint~s$t.yaml
  cp $LADDER/configs/calibration/$CAL configs/calibration/
  sha256sum $LADDER/configs/calibration/$CAL configs/calibration/$CAL   # both lines must show the same hash
done
python tools/make_small_validation_jobs.py --stage scale-identity --scales 30m,10m,3m,1m --scenes $S > jobs-scale-identity.txt
grep -c '^python' jobs-scale-identity.txt                      # must print 5
python tools/run_jobs.py jobs-scale-identity.txt --gpus 0 --per-gpu 1
```

Each `S<tier>-I` line writes `results-scale-ladder/dyadic-invb-K16c-be-paint-s<tier>/$S/seed1703/identity`, the same folder a new job file would. The last section (`SZ`) writes the score of all four tiers to `results-scale-ladder/score-30m-10m-3m-1m-$S/`; trainings not finished yet are listed there as missing, so rerun that one line (`python tools/summarize_ladder.py ...`, the last line of the file) after the ladder has finished. A tier whose calibration has not been written yet (its `-C` not run) cannot run its `identity` line: run the file again later (finished lines are skipped). An interrupted `identity` line is not resumed: `run_jobs.py` evaluates it again from the start in `identity-resume1` (the old folder stays as it is), which the score finds automatically. Because this clone is a different commit, `summarize_v7`'s `SUMMARY.md` will list "预登记 SHA 不一致" for `identity` against the trainings of the same tier; that is expected (`identity` only checks the windows and features, which `summarize_ladder.py` compares window by window). Send `results-scale-ladder/*/$S/seed1703/identity`, `results-scale-ladder/score-*` and `jobs-scale-identity.txt` with step 6.

## 6. Send back

When a tier's file has finished (or as soon as something fails), per machine (small, MB-sized; the large checkpoints stay on disk, please keep them until Jerry says otherwise):

```bash
cd $WORK
nvidia-smi > nvidia-smi.txt
TOOL=full-model/po-jepa-full/tools/pack_results.py
python $TOOL pack results-scale-ladder logs-addon/jobs-scale-30m logs-addon/jobs-scale-10m \
    full-model/po-jepa-full/configs/calibration full-model/po-jepa-full/jobs-scale-30m.txt full-model/po-jepa-full/jobs-scale-10m.txt \
    tmp-parallel-30m/report.txt tmp-parallel-10m/report.txt nvidia-smi.txt --output scale-ladder-machineA.pack.sqlite
python $TOOL verify scale-ladder-machineA.pack.sqlite
```

(Machine B: the same with `3m`, `1m` and `machineB`.) Send the `.pack.sqlite` file to Jerry the usual way. Do not delete `results-scale-ladder/`.

## 7. Later (only when Jerry asks)

- `advection_diffusion`: `python tools/make_small_validation_jobs.py --stage scale-ladder --scales <tier> --scenes advection_diffusion > jobs-scale-<tier>-ad.txt` (needs `features-v7/advection_diffusion-2000`), then steps 4–6 with this file.
- More seeds: Jerry will send a separate job file (the calibration of a tier and scene is reused, not redone).

## 8. Second batch: data-amount control at tier `30m` (8,000 trajectories)

Decided 2026-12-04 (Jerry: with larger models, 2,000 trajectories per scene may be too few). At tier `30m`, `po_jepa_full` and the same-scale Transformer are trained once more on **8,000 trajectories** and compared with the same tier on 2,000. Each scene runs on the machine that ran its ladder. Needs a commit with the `DATA8K` change (Jerry sends it); it runs in its own clone, so the ladder clone is never pulled.

What "8,000" means (`po_jepa/datasets.py`): the 2,000-trajectory dataset unchanged (same trajectories, same validation 1600–1799 and test 1800–1999) plus 6,000 new trajectories 2000–7999 that are all training: training grows from 1,600 to 7,600 trajectories, validation and test stay the same 200 + 200, so both models are scored on exactly the same windows. Calibration (σ_z, λ_t, λ_s) is the one of the 2,000-trajectory tier, never recalibrated: only the training data differ. Same seed, same 20,000 updates (so each training trajectory is seen about 4.75× less often).

Per machine *(est.)*: features about 145 GB more disk (the first 2,000 trajectories are hard links to `features-v7/<scene>-2000`, no extra space), encoding the 6,000 new trajectories about 3–5 GPU-hours, the two `30m` trainings about 30–50 GPU-hours. The training opens one feature file per trajectory it touches, about 7,800 (at most about 8,000): `run.py` raises the open-file limit itself and stops at once with `ulimit -n 16384` in the message if the machine does not allow it.

```bash
cd $WORK
LADDER=$WORK/full-model-ladder/po-jepa-full                     # the clone the 2,000-trajectory ladder ran in
git clone -b full-model https://github.com/ruishenphys/POJEPA.git full-model-data8k
cd full-model-data8k && git checkout <commit Jerry sends>
cd po-jepa-full
S=van_der_pol                                                    # the scene this machine ran
CAL=$S-2000-u20000~dyadic~K16c~invb~be~paint~s30m.yaml          # the 2,000-trajectory calibration of tier 30m
cp $LADDER/configs/calibration/$CAL configs/calibration/
sha256sum $LADDER/configs/calibration/$CAL configs/calibration/$CAL     # both lines must show the same hash
python tools/make_small_validation_jobs.py --stage scale-data --scales 30m --scenes $S > jobs-scale-data-30m.txt
grep -c '^python' jobs-scale-data-30m.txt                        # must print 11
python tools/run_jobs.py jobs-scale-data-30m.txt --gpus 0,1 --per-gpu 1 --stop-if-blocked
```

Start it only after the two `30m` trainings of this scene on 2,000 trajectories have finished: the reuse line checks that every trajectory those trainings actually trained on (their update records and `source-collections/`) is the one the 2,000 features hold now, and stops otherwise. A training finished by resuming (`<dir>-resume1`, …) is picked up by `run_jobs.py` automatically. If one of the two 2,000-trajectory trainings failed (diverged, `FAILED.json`), the reuse and both encode lines are skipped as blocked (they all name those trainings) and `--stop-if-blocked` stops the file after `-A`, so nothing is encoded or trained (also when the 8,000 features already exist from an earlier run): keep the failed folder, wait for the rerun Jerry sends (§1b), then put its finished folder in place of that `--training-run` path in `jobs-scale-data-30m.txt`; if no rerun finishes, the data-amount control of this scene is recorded as not done. The job file runs: `-A` link the first 2,000 trajectories (each is re-simulated and re-rendered and must match the 2,000 cache bit for bit, else it stops) and encode the 6,000 new ones on both cards (needs `$WORK/vjepa2` at commit `204698b45b3712590f06245fbfba32d3be539812` and `$WORK/checkpoints/vjepa2-vitg-fpc64-256.pth`, as in step 3 (b)); `-B` finalize; `-D` the two trainings and one `identity` evaluation (use the `--per-gpu` the speed test of `30m` allowed); `-E` the v7 summary and the score of §1b; `-F` the two step-5b evaluations of `po_jepa_full`. Send back with step 6, adding `results-scale-ladder/dyadic-invb-K16c-be-paint-s30m-n8000` (already under `results-scale-ladder`), `logs-addon/jobs-scale-data-30m` and `full-model-data8k/po-jepa-full/jobs-scale-data-30m.txt`.

**How it will be read (fixed in advance; revised before any result, DATA8K1-fix1, Codex F2/F3).** The score is the one defined in §1b (test, grid 16, mean over T ∈ {1, 2, 4, 8} of the gain over "copy the start frame", in percent). Per scene and model, Δ_data = score(8,000) − score(2,000) (positive = more data helps; the underlying distances go the other way, lower is better). Single seed, so the 2-point rule is a screening rule fixed in advance, not a proof of equality:
- Δ_data ≥ 2.0 points for a model: at 30M parameters that model gains from more data at this budget; the formal training and any larger tier use 8,000.
- |Δ_data| < 2.0 points for both models: "no clear gain from more data at this update budget". This is not written as "2,000 trajectories are enough": with the same 20,000 updates each training trajectory is drawn about 400 times with 2,000 and about 84 times with 8,000, so the 8,000 line may simply have used its data less.
- Both lines of a model are checked for "not trained enough" (§1b). If the 8,000 line is still improving at the end, a small Δ_data is recorded as "8,000 not trained enough" and says nothing about data; if only the 2,000 line is, the comparison is recorded as "training-limited" and not used for a data conclusion.
- ours − TF at 8,000 against ours − TF at 2,000 (same score): if the sign or the "not distinguishable" call changes, the ladder's conclusion at the top tier is written as "depends on the amount of data".

## 9. Painter-only arm at the final candidate tier (only when Jerry sends it)

Decided 2026-12-05 (AUDIT1 #7; Jerry chose on two cards). Above `1m`, about 96% of `po_jepa_full`'s parameters are the painter, which reads the current features and the duration directly; a win over the Transformer could then come from the painter alone. To tell, one more model is trained at the tier the ladder picks as the final candidate, on `van_der_pol` and `double_well`, one line each:

- `painter_only`: the tier's painter alone as the predictor, Ẑ = Z + ρ_p(τ)·D(Z, coordinates, τ) − ρ_e(τ)·Z. Same width, layers, heads, feed-forward, frequencies and gate initial values as the painter inside `po_jepa_full`; its latent input is removed, and there is no read-in/read-out, graph spectrum or latent dynamics. It does not see the actions, and it can write every feature direction (no Π projection). Trained with the JEPA loss only, like the Transformer. Parameters: the tier's painter minus (2·d + 1)·w: 884,610 at `1m` (85.3% of `po_jepa_full`), 2,981,634 at `3m` (94.8%), 9,569,538 at `10m` (95.4%), 29,077,314 at `30m` (95.5%).
- `po_jepa_no_consistency` on both scenes, when the tier is not `1m` (at `1m` it is already in the ladder). Then the steps are "painter only → no-consistency → full", and the Transformer is compared separately. The second step adds a whole group, not one operator: the latent input, the graph spectrum and latent dynamics, the actions, the Π projection, and a change in what the erase gate acts on (painter-only erases in every direction, (1 − ρ_e)·Z at initialisation; the main structure erases only outside the latent subspace, −ρ_e·(I − UUᵀ)·Z). So `po_jepa_no_consistency − painter_only` measures that group as a whole and cannot be credited to one physical operator. The last step adds only the consistency losses.

The lines use the same switches, calibration file and result folder as the tier's ladder lines, so run them **on the machine that ran this tier for these scenes, after its ladder trainings have finished**:

```bash
cd $WORK/full-model/po-jepa-full
git pull                                     # to the commit Jerry sends; no job of this clone may still be running or resuming
T=<tier Jerry names>                         # 1m, 3m, 10m or 30m
python tools/make_small_validation_jobs.py --stage scale-painter-only --scales $T --scenes <scene(s) this machine ran> > jobs-painter-only-$T.txt
grep -c '^python' jobs-painter-only-$T.txt   # 2 per scene (1 per scene at 1m) + 2 summaries (v7 tables, ladder score)
python tools/run_jobs.py jobs-painter-only-$T.txt --gpus 0,1 --per-gpu N    # N as the speed test of this tier allowed
```

A `painter_only` training costs somewhat less than the tier's `po_jepa_full` (no latent dynamics, no consistency branches) *(est.)*. The summary `results-scale-ladder/dyadic-invb-K16c-be-paint-s<tier>/summary-<scenes>-painter-only/` pairs `po_jepa_full − painter_only` and `po_jepa_no_consistency − painter_only` next to the ladder's comparisons, and `score-<scenes>-painter-only/` gives every condition of the tier the ladder score of §1b (it needs the tier's `identity` line, §5c). It also lists "预登记 SHA 不一致" (different preregistration) between these lines and the ladder lines, because the code changed between them. That warning alone does not make a comparison valid or invalid: for every pair whose preregistrations differ, the summary checks that only the source and delivery-manifest digests differ (query sequence, configs, tier, dataset, budget, seed and early stopping must match key by key), that the frozen cache identity, the evaluation query list and the full set of evaluated windows are the same, and that every window (and its swapped-action donor) has the same trajectory manifest. Its table "跨版本配对的兼容性核对" shows the result and the source files that differ. Pairs that fail ("不通过") or cannot be checked ("未核实") are still listed per seed but are left out of the across-seed means, and are listed under "核对未通过". Send back with step 6, adding `logs-addon/jobs-painter-only-<tier>` and the job file.

## 10. Segment-truth arm (only when Jerry sends it)

Decided 2026-12-05 (AUDIT1 #9). The paper claims that predicting in steps (several short segments, each restarted from the previous prediction) is better than one direct prediction. The ladder trains only the direct prediction against the truth; the segmented chain is only asked to agree with it (the consistency term). This arm adds one loss term that also asks the end of the segmented chain to match the truth:

- total loss = the ladder's loss + `w(s) · β · L_JEPA(end of the segmented chain, truth)`, with the same distance as the JEPA term, the same consistency warm-up `w(s)`, and the segmented chain the consistency branch already computes (2^k segments of length T/2^k; no extra forward pass). Intermediate segment ends are not supervised (the training batch holds only the end frame).
- `po_jepa_full` only; every other switch, the calibration file and the trajectories are the tier's ladder line. Results go to their own folders, `results-scale-ladder/dyadic-invb-K16c-be-paint-s<tier>-st<β>/`.
- First at tier `1m`: β = 0.5, 1, 2 on `van_der_pol` and `double_well`, seed 1703 (6 trainings). β = 1 (after the warm-up, the chain's end and the direct prediction get the same distance and the same coefficient) is the main setting; 0.5 and 2 show the sensitivity. Later, at the final candidate tier, β = 1 only.

Run on the machine that ran this tier of the ladder for these scenes, after its ladder trainings have finished (the lines read its calibration file, and the evaluation and comparison lines read its `po_jepa_full`):

```bash
cd $WORK/full-model/po-jepa-full
git pull                                     # to the commit Jerry sends; no job of this clone may still be running or resuming
T=1m                                         # or the tier Jerry names, then add --betas 1
python tools/make_small_validation_jobs.py --stage scale-segment-truth --scales $T --scenes <scene(s) this machine ran> > jobs-segment-truth-$T.txt
grep -c '^python' jobs-segment-truth-$T.txt  # per scene at the default betas: 3 trainings + 4 chain evaluations; + 3 summaries + 1 comparison
python tools/run_jobs.py jobs-segment-truth-$T.txt --gpus 0,1 --per-gpu N    # N as the speed test of this tier allowed
```

The file has three sections: `S<tier>-ST` trains (each about the cost of the tier's `po_jepa_full` *(est.: the term reuses the consistency branch's forward pass)*); `S<tier>-STC` evaluates, on the main test windows, the segmented chain the training supervises (`tools/segment_chain_eval.py`, every k, plus the direct prediction and the one-cycle rollout) for the ladder's `po_jepa_full` (read across versions, `--cross-version`) and for each β (evaluation only, about as many model calls per window as the main evaluation's rollout and a bit more *(est.)*); `S<tier>-STE` writes one summary per β and the paired comparison `results-scale-ladder/dyadic-invb-K16c-be-paint-s<tier>-st-compare/summary-<scenes>/SUMMARY.md`. The comparison first checks that each β run and the ladder's run are the same experiment except β (variant, query sequence, model seed, parameter match, tier config, initial weights, λ_t, λ_s, σ_z, the data source of every test window) and that the evaluations are complete; it refuses otherwise and says what differs. Their preregistration hashes differ by design (β is in the preregistration, and the ladder ran on an older commit). Send back with step 6 (the `-st*` and `-st-compare` folders are already under `results-scale-ladder`), adding `logs-addon/jobs-segment-truth-<tier>` and the job file.

## 11. Method switches (only when Jerry sends one)

Decided 2026-12-05 (headroom analysis §4 item 7; cutoff report part 1). Four switches of our own method, all off in the ladder; Jerry picks at most one after reading the ladder. Details and the derivation: `docs/segments/METHOD.md`. The consistency switches `balanced` and `lambda3m` (consistency audit §5 items 6, 7) and `perp1` (item 8) were added 2026-12-13: `docs/segments/CNORM.md`. The spatial-structure switches `sinv`, `snyq`, `sinvnyq`, `lf-sinvnyq` were added 2026-12-15: `docs/segments/SSTR.md`. The block-moment switches `sdg`, `sinvnyqdg`, `lf-sinvnyqdg` and the Transformer arm `--stage scale-multires-dg` were added the same day (`docs/segments/SSTR2.md`); they stay off unless the gate in SSTR2.md §5 is met (on DINOv2 features it was not: the 2×2 block mean keeps the spot position).

| `--method` | Switch | What it changes | Calibration |
|---|---|---|---|
| `coarse0.1`, `coarse1` | `--coarse-state 0.1` / `1` | adds a label-free coarse-scale loss on the dynamics state (8d + 8 parameters: 520 at `1m`/`3m`, 1,032 at `10m`, 2,056 at `30m`) | reads the tier's ladder calibration; first fits the coarse code once per scene (CPU, `S<tier>-M0`) |
| `painterstop` | `--painter-consistency stop` | the two consistency terms no longer update the painter | reads the tier's ladder calibration |
| `budget0.2` | `--action-budget 0.2` | relaxes the action-path budget of the bounded dynamics from 0.05 to 0.2 (bound constant 0.45 → 0.6) | recalibrates (`S<tier>-MC`) |
| `widedyn` (tiers `1m`, `3m` only) | `--dynamics-width wide` | doubles the inner dynamics widths, painter feed-forward shrinks to keep the same Transformer | recalibrates |
| `taper0.05` | `--cutoff-taper 0.05` | smooths the eigenvalues fed to the damping/rotation network near the spectral cutoff | recalibrates |
| `balanced` (CNORM, 2026-12-13) | `--consistency-normalization balanced` | divides the temporal consistency defect by the first-order coefficient c₁(Π)² instead of c(Π)², and the spatial one by 1 instead of τ², so that long durations carry a comparable share of the consistency pressure | recalibrates (calibration file `…~cnbal.yaml`) |
| `lambda3m` (CNORM; tiers `1m`, `10m`, `30m`) | `--consistency-weights-from 3m` | takes λ_t, λ_s from the `3m` tier's calibration (σ_z stays this tier's) | no calibration; the `3m` tier must have been calibrated on this machine |
| `perp1` (CNORM, 2026-12-13) | `--complement-eigenvalue unit` | the damping/rotation of the complement field reads the constant eigenvalue 1 (centre of the normalised Laplacian spectrum) instead of the mean of the truncated eigenvalues, which changes with the grid | recalibrates (calibration file `…~perp1.yaml`) |
| `sinv` (SSTR, 2026-12-15) | `--space-structure inv` | the spatial consistency term becomes scale-invariant, ‖δ‖² / (‖RΔ_h‖² + ‖Δ_H‖² + ε): scaling all predicted motion by α leaves it nearly unchanged (exactly up to ε, 10⁻³ of the batch median true-change energy), so the pull towards "no motion" drops to the order of ε/D; samples whose own change is far below the batch median still feel it | recalibrates (calibration file `…~sinv.yaml`) |
| `snyq` (SSTR) | `--space-structure nyq` | the painter's position features drop the frequencies above the Nyquist limit of each grid (f = 8 on 8×8 and 12×12, where it was a constant or posed as f = 4); 16×16 forward unchanged | recalibrates (`…~snyq.yaml`) |
| `sinvnyq` (SSTR) | `--space-structure inv-nyq` | both of the above | recalibrates (`…~sinvnyq.yaml`) |
| `lf-sinvnyq` (SSTR) | `--structure lf --space-structure inv-nyq` | lifted-flow structure plus both spatial switches (the formal-method candidate: under LF the spatial term is the only consistency term in training) | recalibrates λ_s (`…~lf~sinvnyq.yaml`) |
| `sdg` (SSTR2) | `--space-structure dg` | pooled 8×8 coarse inputs also carry the 2×2 block first moments, read in by a zero-initialised d×d matrix (16×16 unchanged) | recalibrates (`…~sdg.yaml`) |
| `sinvnyqdg` (SSTR2) | `--space-structure inv-nyq-dg` | all three spatial switches | recalibrates (`…~sinvnyqdg.yaml`) |
| `lf-sinvnyqdg` (SSTR2) | `--structure lf --space-structure inv-nyq-dg` | lifted-flow structure plus all three | recalibrates λ_s (`…~lf~sinvnyqdg.yaml`) |

Every training line is the tier's `po_jepa_full` ladder line plus the one switch, with its own output folder `results-scale-ladder/dyadic-invb-K16c-be-paint-s<tier><label>/`; it is compared with the tier's ladder Transformer. Run on the machine that ran this tier of the ladder for these scenes, after its ladder trainings finished:

```bash
cd $WORK/full-model/po-jepa-full
git pull                                     # to the commit Jerry sends; no job of this clone may still be running or resuming
T=1m; M=<method Jerry names>
python tools/make_small_validation_jobs.py --stage scale-method --method $M --scales $T --scenes <scene(s) this machine ran> > jobs-method-$M-$T.txt
grep -c '^python' jobs-method-$M-$T.txt
python tools/run_jobs.py jobs-method-$M-$T.txt --gpus 0,1 --per-gpu N    # N as the speed test of this tier allowed
```

A training costs about the same as the tier's `po_jepa_full` *(est.; `widedyn` slightly more in the dynamics, not measured)*. Send back with step 6, adding `logs-addon/jobs-method-<method>-<tier>` and the job file; for the coarse loss also `configs/coarse/*.json`.

## 12. Action response channel (B1; only when Jerry sends it)

Added 2026-12-06 (design and checks: [`docs/segments/B1.md`](docs/segments/B1.md)). A prototype on frozen models found that the painter predicts better when it also reads how the latent dynamics responds to the actions: the response state S_τ = ∫ e^{𝒜(τ−s)} B(X_0) a(s) ds, computed in the same integration as the state (it does not feed back into the state). The switch `--action-response on` adds one bias-free linear input κ·S_τ (κ = 20) to every painter token and trims the painter's feed-forward width so the parameter count and the chosen Transformer stay the same (`python tools/scale_table.py --english --action-response on`). `--action-response noprop` is the control arm without the propagator (S⁰_τ = ∫ B(X_0) a(s) ds). With the switch off (the default) nothing changes, bit for bit.

The arms change the forward pass, so each recalibrates λ (its calibration file ends in `~ar` / `~arnp`), and results go to their own folders, `results-scale-ladder/dyadic-invb-K16c-be-paint-s<tier>-ar/` and `…-arnp/`. Run them on the machine that ran this tier for these scenes, after its ladder trainings have finished (they are compared with that tier's `po_jepa_full` and Transformer):

```bash
cd $WORK/full-model/po-jepa-full
git pull                                     # to the commit Jerry sends; no job of this clone may still be running or resuming
T=<tier Jerry names>                         # 1m, 3m, 10m or 30m
python tools/make_small_validation_jobs.py --stage scale-action-response --scales $T --scenes <scene(s) this machine ran> > jobs-action-response-$T.txt
grep -c '^python' jobs-action-response-$T.txt   # per scene and arm: 1 calibration + 1 training; + 1 summary per arm (10 for 2 scenes, 2 arms)
python tools/run_jobs.py jobs-action-response-$T.txt --gpus 0,1 --per-gpu N    # N as the speed test of this tier allowed
```

`--responses on` leaves out the control arm. A training costs about the same as the tier's `po_jepa_full` *(est.: one more linear map per token and a second small recursion inside the integration)*. Send back with step 6, adding `logs-addon/jobs-action-response-<tier>`, the two result folders and the job file.

## 13. Consistency split at tier `1m` (only when Jerry sends it)

Added 2026-12-13 (design and checks: [`docs/segments/SPLIT.md`](docs/segments/SPLIT.md)). At tier `1m` the no-consistency control scored above `po_jepa_full`; to see which consistency term costs the points, two single-term ablations of `po_jepa_full` are trained: `po_jepa_time_only` (temporal consistency only, λ_s = 0) and `po_jepa_space_only` (spatial consistency only, λ_t = 0). The other λ is the tier's calibrated value; the model and its initial weights are those of `po_jepa_full`. Each line is the tier's ladder `po_jepa_full` line with only `--condition` changed, and writes into the tier's ladder result folder, next to `po_jepa_full`, the no-consistency control and `identity`. (The third arm, "consistency gradients do not reach the painter", is §11 `painterstop`.)

Run it from the same second clone as the learning-rate rerun (never pull the ladder clone), after copying the tier's ladder calibration file into its `configs/calibration/` (there are no calibration lines):

```bash
python tools/make_small_validation_jobs.py --stage scale-split --scales 1m --scenes double_well > jobs-scale-split-1m.txt
grep -c '^python' jobs-scale-split-1m.txt     # per scene 2 trainings; + 2 summaries (v7 tables, ladder score)
python tools/run_jobs.py jobs-scale-split-1m.txt --gpus 0,1 --per-gpu N    # N as the speed test of this tier allowed
```

A training costs a little less than the tier's `po_jepa_full` (one consistency branch is skipped) *(est.)*. The summaries `summary-<scenes>-split/` (`po_jepa_full − po_jepa_time_only`, `po_jepa_full − po_jepa_space_only`, checked across versions as in §9) and `score-<scenes>-split/` (`po_jepa_time_only − po_jepa_full`, `po_jepa_space_only − po_jepa_full`, same 2-point rule as §1b) go into the tier's result folder. Send back with step 6, adding `logs-addon/jobs-scale-split-1m` and the job file.

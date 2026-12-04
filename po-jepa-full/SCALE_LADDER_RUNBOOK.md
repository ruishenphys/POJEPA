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
<!-- scale_table:end -->

`base` is the current small-validation size and is not part of the ladder. The configuration of every tier is `po-jepa-full/configs/train/scale.yaml`.

Per tier: 2 calibrations, 1 check, 4 trainings (2 scenes × 2 models), 1 summary; tier `1m` has 2 more trainings (the no-consistency control on both scenes), 6 in all. Early stopping can end a training at update 10,000 at the earliest (when the best validation was 4 or more validations earlier). In all: **18 trainings** for the 4 tiers on two scenes.

| | GPU time *(est.)*, not measured |
|---|---|
| One 30m or 10m `po_jepa_full` training alone on a card | 15–25 hours |
| All 16 main trainings (VdP + DW) | 140–200 GPU-hours |
| The 2 `1m` no-consistency controls | small next to the above (a `1m` model, and cheaper per update than `po_jepa_full`) |
| Wall clock on 4 cards with several jobs per card | about 1 day |
| Wall clock on 2 cards | about 2–3 days |
| `advection_diffusion` later (8 more trainings) | about half of the above |

Step 4 measures the real speed of each tier; please send its numbers before starting the long runs if they are far from this table.

## 1b. How the results will be read (fixed in advance, decided 2026-12-04)

Written down before any result exists, so the reading cannot be adjusted to the outcome. Nothing here changes what runs.

- **Under 2 points, no winner.** With one seed, if |ours − TF| (the mean over the four prediction durations) is below 2 points, the tier is recorded as "not distinguishable", not as a win or a loss. Seed-to-seed spread of about 2 points was measured on the prototypes; the formal training with 3 seeds decides wins and losses, the ladder only looks for where the gain stops.
- **Still rising, no saturation.** If a model's best validation is its last one and the last 4 validations were still improving, that tier is recorded as "not trained enough" and is not used to call saturation.
- **Diverged or flat, not saturation.** A training that diverges or whose validation score barely moves is recorded as a learning-rate problem, not as saturation or a loss. It is rerun once at one third of the learning rate (1e-3 / 3); that rerun comes as a separate job file from Jerry and is not part of this package.
- **Difference over training, from the existing records.** For every tier, ours − TF is also read against the update count from the validation records both models already write every 1,000 updates (`report.json`), with no extra training. If the sign changes with the number of updates, the result is written as "depends on training amount", and the formal training then uses at least the ladder's training amount.

- **The no-consistency control (tier `1m`).** `po_jepa_no_consistency` − `po_jepa_full` is read with the same 2-point rule. If the full model loses to the Transformer by 2 points or more and the control is 2 points or more better than the full model, the result is written as "the consistency losses hold the model back at this size", not as a limit of the structure; if the control is not better, the loss stays a loss of the structure. With one seed and one tier this is an indication for the formal training, not a conclusion.
- **Consistency too strong.** The weights of the two consistency losses are calibrated once, early, when the painter is still near zero. For every `po_jepa_full` line, the median of the measured consistency share after the warm-up (`consistency_monitor.median_share` in `report.json`, per term: weighted consistency gradient / JEPA gradient) is compared with the calibration target (`consistency_monitor.rho`). A median above 3 × rho for either term is recorded as "consistency too strong" and read together with the no-consistency control; the existing early check only catches "too weak".
- **Beyond the training durations, only stitched predictions.** Training durations go up to 8 cycles. The painter takes the duration τ as an input and its gates are 1 − exp(−rτ), so a direct prediction past 8 cycles extrapolates in τ. For models with the painter, results past 8 cycles are reported only as stitched (segmented) predictions; direct predictions past 8 cycles are marked "extrapolation" and not used in comparisons.

This is why step 6 sends back the full result folders (validation records included) and why the checkpoints stay on disk.

## 2. Which machine runs what

The tiers are independent: each has its own job file, calibration files and result folder, so they can run on different machines.

- Suggested split over 4 cards: **machine A (2 cards): `30m` and `10m`; machine B (2 cards): `3m` and `1m`.**
- With only one machine of 2 cards: run all four, largest first (`30m`, `10m`, `3m`, `1m`).
- A scene/tier pair (both its models) must stay on one machine and one environment, so the comparison inside it is fair.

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
  grep -c '^python' jobs-scale-$t.txt        # must print 8
done
python tools/run_jobs.py jobs-scale-30m.txt --gpus 0,1 --only S30m-C,S30m-C2   # calibration (300 updates + 32 gradient batches per scene), then the check: ~10–60 min (est.)
python tools/run_jobs.py jobs-scale-10m.txt --gpus 0,1 --only S10m-C,S10m-C2   # same for each tier this machine runs
```

A failure in a `-C` or `-C2` section stops that file: send its log (`$WORK/logs-addon/jobs-scale-<tier>/`) before going on.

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

**`gradients ... non-finite` means the model diverged.** That is a result, not a hardware fault: do not rerun it, note the line and update, the other jobs go on. The summary section (`-E`) runs at the end; its `SUMMARY.md` lists the other v7 conditions (no_consistency, identity, AC) as missing, which is expected here.

Short status at any time (reads files only, a few KB):

```bash
python tools/run_status.py ../../results-scale-ladder/dyadic-invb-K16c-be-paint-s30m --trace --output status-scale-30m.md
```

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

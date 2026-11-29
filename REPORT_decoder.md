# Report: affordance decoder, category read-out and Gate 2 (2026-11-29)

Plan: approved plan (decoder decisions 1-6, ambiguity readings 1-9, Gate 2 rule (a)/(b)/(c)),
run under the "away" rules: no stops except the hard stop conditions. Nothing is committed.

**Outcome: Gate 2 PASSES on IIT-AFF val** (a, b pass; c, not deciding, also passes). No hard stop
condition was hit. As instructed, I stopped after reporting Gate 2: no Plan B1, no test split, no
lr grid, no rule changes. One finding needs your attention before anything else: the aggregate
pass comes from the lab frames; on ImageNet photos the decoder is BELOW the oracle (section 8).

Python on Windows: `/c/Users/aebul/anaconda3/envs/pcaff/python.exe` (plain `python` is the base
env with a different torch). Below `PY` means this interpreter.

---

## Step 0 - decisions recorded
Files: `CLAUDE.md` (changed), `configs/decoder.json` (new).
- CLAUDE.md Design: new bullet "Decoder decisions (fixed 2026-11-29 before any decoder result)".
- CLAUDE.md Gates: the old Gate 2 line is **replaced** (not duplicated) by the approved rule (a)/(b)/(c).
- `configs/decoder.json`: every number of this module (hidden 64, threshold logit 0, BCE:Dice 1:1,
  Dice smooth 1, standardizer 1,024 crops / seed 0 / std_min 1e-3, AdamW 1e-3 / 1e-4, batch 16,
  30 epochs, patience 5, flip 0.5, seeds 0-2, 4 workers, eval T 10 / chunk 4 / drift every 10th crop /
  10,000 bootstrap resamples, seed 0). Copied into every run's config.json.

## Step 1 - plain VGG16 features == PVGG16 t = 0
Files: `src/features.py`, `tests/test_features.py` (new).
- `VGG16Features`: frozen torchvision VGG16 `features[:30]`, inplace off, eval mode, returns the
  reps at layers 3, 8, 15, 22, 29 (= PCoder hooks, pvgg16_shared.py L19-51). Used for training,
  where it costs ~1/8 of a PC step.
- Test: shapes == `REP_SHAPES`; reps equal PVGG16 t = 0 reps. **max|diff| = 0 at all five layers
  on cpu and cuda** (mps skipped on Windows). Hard stop not triggered.

## Step 2 - metrics and grouped bootstrap
Files: `src/metrics.py` (new), `src/analysis.py` (changed: `image_key`, `_miou_rows`,
`grouped_miou_bootstrap_samples`, `grouped_miou_bootstrap_ci`), `tests/test_metrics.py` (new).
- Per crop and class TP/FP/FN (logit > 0 = positive; invalid pixels excluded), scores from counts
  summed over the split; absent classes (TP+FP+FN = 0) are NaN and left out of the mean.
- Bootstrap: resamples whole images (`iit/<stem>`), mIoU from summed counts, paired. `paired_bootstrap_ci`
  stays for top-1 only.
- Hand tests: 4x4 two-class case, logit exactly 0, invalid pixels, region restriction, absent class,
  sum-vs-mean (0.4 vs 0.625), top-1, two-group bootstrap with exact distribution
  {1/2: 25 %, 0: 25 %, 1/3: 50 %} and CI [0, 0.5], groups stay together, identical inputs -> 0, seeded.

## Step 3 - object-mask oracle (IIT-AFF val only)
Files: `src/baselines.py`, `tests/test_baselines.py`, `scripts/run_object_mask_baseline.py` (new).
Run: `results/objmask_iit_aff_val_20261129-153808/`.
- Silhouette = valid & union of labelled pixels; each affordance present in the crop is predicted
  over the whole silhouette (TP = part, FP = silhouette - part, FN = 0).
- **Reproduced exactly**: 2,805 crops, 667 single-affordance, mIoU 0.473; display 0.966,
  w-grasp 0.648, engine 0.601, hit 0.538, contain 0.520, grasp 0.358, support 0.255, cut 0.215,
  pound 0.155. Hard stop not triggered. Test split not run (as instructed).

## Step 4 - decoder, category read-out, standardizer, loss
Files: `src/decoder.py`, `tests/test_decoder.py` (new).
- `FeatureStandardizer`: fixed per-channel mean/std from 1,024 seeded train crops at t = 0, each
  feature cell weighted by its `downsample_valid` fraction (your fix 3), std clamped at 1e-3.
- `AffordanceDecoder` (hypercolumn MLP, 94,857 params for K = 9; 94,727 for K = 7),
  `CategoryReadout` (linear on valid-weighted mean-pooled features, 14,730 params IIT-AFF; 25,041 UMD).
- `affordance_loss` = BCE (mean over valid px and K) + mean per-class soft Dice (smooth 1).
- Tests (10): shapes, parameter counts == plan table, masked mean hand case, thin strip at pc5
  (weights 0.625, area preserved), pooling ignores padding, loss hand value log 2 + 0.4, zero
  gradient at invalid pixels, standardizer gives mean 0 / var 1 on its own data.

## Step 5 - training code and smoke run
Files: `src/train_decoder.py`, `scripts/train_decoder.py`, `tests/test_train_decoder.py` (new).
Smoke run: `results/train_decoder_iit_aff_smoke_20261129-154117/` (400 train / 160 val crops, 2 epochs, seed 0).
- First-epoch loss 1.663 -> 1.043; GPU memory 1.77 GB allocated / 2.36 GB reserved at batch 16 (no OOM).
- Profiling (ms/image): features 3.4, standardizer 0.3, heads fwd+bwd 6.3, loader 4.5 (runs in
  parallel). **Measured ~11.6 ms/image vs the 6-7 ms estimate: < 2x, so not a stop.**
- Test: CPU, synthetic crops: loss decreases, same seed -> identical weights, flip consistent on
  image / target / valid.

## Step 6 - full IIT-AFF training, 3 seeds
Run: `results/train_decoder_iit_aff_20261129-154404/` (7,326 train / 2,805 val crops).
- No NaN. Loss falls within the first epoch (seed 0/1/2: 1.203 -> 0.508, 1.199 -> 0.498,
  1.168 -> 0.514) and keeps falling afterwards. Hard stop not triggered.
- Time: standardizer 29 s; seed 0/1/2 = 26.8 / 24.4 / 34.3 min (15 / 14 / 20 epochs, patience 5);
  train 11.5-11.6 ms/image, val 6.7-8.0 ms/image; GPU 1.72 GB allocated / 2.56 GB reserved.

| seed | stop epoch | best decoder epoch | val mIoU | best category epoch | val top-1 |
|---|---|---|---|---|---|
| 0 | 15 | 10 | 0.5222 | 7 | 0.8763 |
| 1 | 14 | 9 | 0.5204 | 7 | 0.8727 |
| 2 | 20 | 14 | 0.5248 | 15 | 0.8734 |

Curves (seed 0, per epoch; seeds 1-2 look the same, full logs in `train.log` / `seed*/log.json`):

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train loss | .644 | .468 | .444 | .423 | .409 | .392 | .392 | .387 | .377 | .374 | .370 | .360 | .358 | .352 | .352 |
| val loss | .853 | .841 | .837 | .839 | .839 | .834 | .835 | .833 | .835 | .834 | .834 | .832 | .836 | .835 | .839 |
| val mIoU | .470 | .499 | .509 | .505 | .506 | .517 | .516 | .514 | .515 | .522 | .515 | .521 | .520 | .521 | .518 |
| val top-1 | .840 | .855 | .867 | .864 | .867 | .873 | .876 | .872 | .867 | .871 | .871 | .871 | .870 | .871 | .868 |

Observation (not acted on): train loss halves while val loss stays almost flat (0.85 -> 0.83)
and val mIoU plateaus after ~6 epochs. Val is held-out lab sessions + official ImageNet val, so
this looks like a train/val gap rather than a failure. The lr grid needs your decision; I did not run it.

## Step 7 - PVGG16 evaluation on IIT-AFF val, clean, t = 0..10
Files: `src/evaluate.py`, `scripts/evaluate_decoder.py` (new).
Run: `results/eval_iit_aff_val_clean_main_20261129-171033/` (fixed + PCoderN, batch 16, cuda).
- **t = 0 consistency: PASS.** PVGG16 t = 0 counts vs the plain-VGG16 counts saved at training:
  at most 3 pixel counts differ out of ~41.6 M per seed (rel. diff 2.4e-8 / 2.4e-8 / 7.2e-8,
  criterion <= 1e-6), category logits identical (max diff 0.0). The few pixels are float noise at
  the threshold.
- **Time: 95 min, 2.03 s/image, vs the 0.33 s/image estimate (~6x).** Not a hard-stop rule (that
  one is for the step 5 smoke), but it matters for planning. Known contributors, not separable in
  this run: (1) the full test suite ran on the same GPU for ~79 of the 95 min; (2) Windows showed
  0.51 GB of the process's GPU memory spilled into shared system memory (the same slow-down as
  batch 32 in CLAUDE.md); (3) weighted F-beta on CPU at t = 0 and 10 (~34k maps x ~12 ms, ~7 min).
  The script prints no progress lines, so I could not see the rate while it ran.
  **Re-measured alone on the GPU (2026-11-29, nothing else running; F-beta off; 128 val crops, t = 0..10,
  progress line per batch; shared memory from Windows "GPU Process Memory" counters, sampled every ~1 s):**

  | batch | s/image after batch 1 | s/image incl. start | max allocated | max reserved | dedicated (Windows) | shared (Windows) |
  |---|---|---|---|---|---|---|
  | 16 | **0.338** | 0.521 | 3.76 GB | 5.10 GB | 4.89 GB | 0.46 GB |
  | 12 | 0.355 | 0.534 | 3.10 GB | 4.14 GB | 3.99 GB | 0.45 GB |

  Runs: `results/eval_iit_aff_val_clean_main_speed_bs16_20261129-210058`, `..._speed_bs12_20261129-210214`.
  - Steady state matches the plan estimate (0.33 s/image). The first batch costs ~25 s once per run
    (spawned loader workers, CUDA start-up).
  - **Correction:** shared memory is ~0.45 GB at both batch sizes, even at batch 12 with only 4 of 6 GB
    dedicated in use. So it is not a spill from memory pressure (most likely pinned host buffers,
    `pin_memory=True`, which Windows counts as shared). The 0.51 GB seen during the slow run was the
    same thing. The slow run (2.03 s/image) is then explained by sharing the GPU with the test suite
    plus F-beta on CPU (~34k maps x ~12 ms, roughly +0.15 s/image; not re-measured).
  - Batch 12 gives the same counts (one seed's mIoU differs in the 4th decimal, threshold float noise),
    is ~5 % slower and needs ~1 GB less reserved memory: a fallback, not needed for the main runs.
  - Projected time per (condition, PC variant), F-beta off: IIT-AFF val ~16 min, IIT-AFF test ~24 min,
    UMD category test ~26 min, UMD novel test ~15 min (+ ~0.5 min start-up each).
- GPU memory: 3.76 GB allocated / 5.10 GB reserved (peak).
- Drift on clean val (281 crops, Gate 1 definition), mean at t = 10: pc1..pc5 = 0.037, 0.076,
  0.119, 0.169, 0.151; settles by t ~ 4. Close to Gate 1 (0.04, 0.08, 0.12, 0.17, 0.14 at t = 15).

## Step 8 - Gate 2
Files: `src/gate2.py`, `tests/test_gate2_rule.py`, `scripts/summarize_gate2.py` (new); `README.md` (changed: section "Decoder, category read-out and Gate 2").
Run: `results/gate2_summary_20261129-184540/` (`summary.md`, `gate2.json`).

| rule | result | numbers |
|---|---|---|
| (a) mean mIoU(0) > oracle and bootstrap CI low > 0 | **PASS** | 52.25 vs 47.31; diff +4.94 pp, 95 % CI [+3.52, +6.27] (1,748 images) |
| (b) seed std <= 1.0 pp | **PASS** | mIoU 0.22 pp, top-1 0.19 pp |
| (c) clean stability [not deciding] | **PASS** | mIoU change +0.22 pp (seeds +0.19, +0.21, +0.27), top-1 +0.02 pp |

Per class, t = 0 (seed mean, %):

| affordance | decoder | restricted to silhouette | oracle |
|---|---|---|---|
| hit | 76.5 | 79.7 | 53.8 |
| contain | 67.9 | 73.5 | 52.0 |
| grasp | 50.6 | 57.8 | 35.8 |
| pound | 28.5 | 31.7 | 15.5 |
| cut | 30.1 | 32.3 | 21.5 |
| support | 30.7 | 32.6 | 25.5 |
| engine | 56.6 | 61.5 | 60.2 |
| w-grasp | 59.4 | 66.3 | 64.8 |
| display | 70.0 | 78.5 | 96.6 |
| **mIoU** | **52.25** | **57.11** | **47.31** |

Clean curve, seed mean (%): mIoU 52.25 at t = 0, 52.52 at t = 1, then 52.47 from t = 4 on; top-1
87.42 -> 87.44. Mean F1 0.668 -> 0.670 (seed 0). Weighted F-beta (per crop and affordance present,
then mean): t = 0 / 10 = 0.589 / 0.587, 0.586 / 0.584, 0.593 / 0.592.

## Step 9 - weighted F-beta (Margolin 2014)
Files: `src/metrics.py`, `tests/test_metrics.py`, `src/evaluate.py`, `scripts/evaluate_decoder.py` (changed, already listed above).
- Port of WFb.m (beta = 1), crop cut to the valid rectangle, NaN for absent classes. Hand tests:
  perfect = 1; half-confident single pixel = 2/3; one FP at distance 2 -> P = 1/(1+b), b = 2 - 0.5^0.4;
  padding ignored. Computed at t = 0 and T only.

## Full test suite (Windows, pcaff env)
`PY -m pytest tests -q`: **143 passed, 10 skipped, 1 deselected** (skips = MPS-parametrised
cases, no MPS on Windows; deselected = the `slow` marker). 79 min wall time because it shared the GPU
with the evaluation (normally much shorter).

---

## 8. Things to look at before going on
1. **ImageNet photos vs lab frames (important).** Seed-mean val mIoU at t = 0:

   | group | crops | decoder | oracle | top-1 |
   |---|---|---|---|---|
   | imagenet | 1,510 | 47.45 | **66.31** | 90.2 % |
   | lab | 1,295 | 54.12 | 37.13 | 84.1 % |

   Gate 2 (a) is decided on the aggregate (rule unchanged), and it passes. But the decoder beats the
   oracle only on lab frames; on ImageNet photos the silhouette oracle is 19 pp better. Probably
   ImageNet objects are dominated by parts that fill most of the object (e.g. display), so the
   silhouette is already a good answer there. This is a guess: I did not compute per-class numbers
   per group. The pass is real under the rule, but "part-level information" holds clearly only for
   the lab subset. Your call how to word / whether to look deeper.
   **Follow-up (2026-11-29, after the report; val counts only, descriptive):**
   `results/gate2_groups_20261129-200317/summary.md` (`scripts/analyze_gate2_groups.py`),
   pictures in `notebooks/02_decoder_predictions.ipynb`.
   - Single-affordance crops: 42.3 % of ImageNet val crops vs 2.2 % of lab crops; the oracle is
     perfect on them by construction (ImageNet single: decoder 35.3 vs oracle 100 mIoU).
   - Lab silhouettes include neighbouring tools (overlap decision), so the oracle is weak there:
     median part share of the silhouette e.g. cut 12.6 % (lab) vs 58.1 % (ImageNet), pound 9.0 vs
     37.2, support 13.6 vs 69.3.
   - Even on multi-affordance ImageNet crops the decoder stays below the oracle (44.2 vs 57.9), and
     per-class decoder IoU is lower on ImageNet than on lab for most classes (e.g. grasp 39.6 vs 57.9,
     engine 42.2 vs 67.4). Lab val sessions show the same physical tools as train sessions, ImageNet
     photos do not; this may make lab easier for the decoder (not tested).
   - Decision (user, 2026-11-29): the decoder stays as frozen; changing it now to close the ImageNet
     gap would be a design change after seeing results. Kept as a **limitation**: lab results may
     reflect familiar objects, because the same physical tools reappear in different sessions
     (hypothesis, not tested). Our test for unseen categories is UMD's novel split.
2. **Bootstrap independence.** Resampling is by image stem (frozen rule). Neighbouring lab frames
   of one session are near-identical, so the effective sample size is smaller and the CI
   [+3.5, +6.3] is probably too narrow. A session-level bootstrap would be a more conservative check.
   I did not run it because it is not part of the rule.
   **Follow-up (diagnostic, Gate 2 rule unchanged):** `results/gate2_bootstrap_units_20261129-205053/summary.md`
   (`scripts/bootstrap_units_gate2.py`). Decoder - oracle mIoU = +4.94 pp in every row:

   | unit | units | 95 % CI (pp) |
   |---|---|---|
   | image (Gate 2 rule) | 1,748 | [+3.52, +6.27] |
   | lab session / ImageNet image | 1,294 | [-1.23, +7.82] |
   | same, resampled within imagenet and lab | 1,294 | [+0.75, +7.15] |
   | ImageNet only, image | 1,274 | -18.86, [-20.83, -16.88] |
   | lab only, session | 20 | +16.97, [+6.77, +21.11] |

   With session units the unstratified CI includes 0: resamples then vary the imagenet / lab mix,
   and the two groups have opposite signs. Stratified, the lower bound stays above 0 (+0.75).
   Lab rests on 20 sessions, so its CI is only approximate.
3. **PC on clean images moves almost nothing** (+0.2 pp mIoU, settles by t ~ 4), with drift at
   Gate 1 levels. So on clean images the decoder stays at its operating point; the real question is
   for degraded images.
4. **Eval cost.** Even at the planned 0.33 s/image, IIT-AFF test is ~23 min per
   (condition, PC variant), so 13 conditions x main ~ 5 h, plus ~5 h per ablation. The measured
   2.03 s/image needs to be re-measured alone on the GPU (with a progress line) before the
   degradation runs. **Done:** 0.338 s/image alone at batch 16 (step 7).

## UMD val, category and novel splits (2026-11-29; reported only, Plan B1 is decided on IIT-AFF)
Same scripts and `configs/decoder.json`, unchanged; standardizer fitted on each run's own train split.
Plan defaults D1-D4 approved (both bootstrap units reported; novel without top-1; small val accepted;
nothing on test, no lr grid).

**Runs**
- Oracle: `results/objmask_umd_category_val_20261129-220033`, `results/objmask_umd_novel_val_20261129-220107`.
- Training: `results/train_decoder_umd_category_20261129-220301` (17 categories),
  `results/train_decoder_umd_novel_20261129-222447` (no category read-out); smoke run
  `results/train_decoder_umd_category_smoke_20261129-220123`.
- Evaluation (PVGG16, t = 0..10, F-beta at t = 0 and 10): category = `results/eval_umd_val_clean_main_20261129-224916`,
  novel = `results/eval_umd_val_clean_main_20261129-225707` (folder names lack the split kind; fixed in
  `scripts/evaluate_decoder.py` for later runs, these two keep their names).
- Gate 2 numbers: `results/gate2_summary_20261129-230230` (category), `results/gate2_summary_20261129-230233` (novel);
  tool-level bootstrap: `results/gate2_bootstrap_units_20261129-230248` (category), `..._20261129-230254` (novel).

**Validation split caveats (D3)**
- UMD val is 1 tool per category taken from the train side: 12 tools (category), 8 tools (novel).
- Category split: **5 of 17 categories are missing from val** (pot, scoop, shears, shovel, tenderizer: only one
  tool on the train side), so the category head's checkpoint is chosen on 12 categories. After giving a tool
  to val, hammer, mallet and saw have a single training tool.
- Novel val contains the **same 8 categories as novel train** (val tools held out from the train side); the
  9 unseen categories exist only in the novel test split.

**Training** (no NaN; loss falls within the first epoch, ~1.2 -> ~0.27 (category) / ~1.05 -> ~0.22 (novel),
and keeps falling). 6-8 min per seed, 11.2-11.7 ms/image, 1.70 GB allocated.
Val mIoU peaks early (best decoder epoch 2 / 2 / 4 for category, **1 / 1 / 1 for novel**) and then drops a
little while train loss keeps falling: with few physical tools the decoder seems to fit the training tools
fast. Reported only; protocol unchanged.

**Evaluation**: t = 0 consistency PASS, counts identical (max diff 0). 0.39-0.40 s/image with F-beta at 2
timesteps (vs 0.338 without), 3.75 GB allocated / 5.35 GB reserved.

| (val, clean, t = 0, seed mean) | UMD category | UMD novel |
|---|---|---|
| decoder mIoU | 46.57 | 54.58 |
| decoder restricted to silhouette | 48.70 | 57.47 |
| object-mask oracle | 56.54 | 53.70 |
| decoder - oracle, frame bootstrap (Gate 2 rule unit) | **-9.91 [-11.59, -8.19]** | **+0.90 [-1.08, +2.85]** |
| decoder - oracle, tool bootstrap (approved unit) | -9.91 [-32.36, +3.73], 12 tools | +0.90 [-28.80, +11.09], 8 tools |
| (a) holds | no | no |
| seed std mIoU / top-1 (pp) | 0.14 / 0.88 | **1.31** / n/a |
| (b) holds | yes | no |
| (c) clean change mIoU / top-1 (pp) | -0.07 / -0.00 | -0.01 / n/a |
| category top-1 | 57.8 % (17-way) | n/a |
| weighted F-beta t = 0 (seeds) | 0.619, 0.632, 0.600 | 0.688, 0.718, 0.707 |

With 12 / 8 tools the tool-level CIs are too wide to say anything; the frame-level CIs are too narrow
(frames of one tool are near-copies). Clean drift is the same as on IIT-AFF (pc1..pc5 at t = 10 ~ 0.04,
0.08, 0.12, 0.16, 0.14) and PC changes clean mIoU by < 0.2 pp.

**Per tool** (decoder / oracle IoU per present affordance, seed mean; descriptive):
- Category val: the deficit comes from a few tools: trowel_02 scoop 0.01 / 0.64, mallet_02 pound 0.17 / 0.70,
  turner_04 support 0.33 / 0.80, ladle_01 grasp 0.53 / 0.70, contain 0.40 / 0.51. The decoder is ahead on
  e.g. knife_03, hammer_04, cup_02, mug_03. Category top-1 per tool is 0.00-0.06 for cup_02, mallet_02,
  trowel_02, ladle_01 (look-alike categories: cup / mug, mallet / hammer, ...; confusions not tabulated).
- Novel val: mallet_02 pound 0.26 / 0.70, spoon_01 scoop 0.37 / 0.61, turner_01 support 0.42 / 0.64 behind;
  hammer_03 pound 0.77 / 0.37, mug_07, knife_07, turner_01 grasp ahead.

**Novel val, decoder - oracle (separate line, as asked):** +0.90 pp, frame CI [-1.08, +2.85], tool CI
[-28.80, +11.09] (8 tools): **no clear difference** on unseen tools of seen categories. This is a partial test
of the lab "familiar objects" hypothesis (instance familiarity), with the dataset difference as a confound
(UMD: one tool on a table, no clutter, so the oracle is strong). Unseen categories: novel test split (later).

## Decisions I took on my own (simplest option / plan default)
- Smoke training used 400 train / 160 val crops and 2 epochs instead of 200 / 1 (1 epoch cannot
  show a decreasing per-epoch curve; still small).
- Weighted F-beta at t in {0, T} only (CPU cost, ~12 ms per map), as proposed in ambiguity 2.
- t = 0 consistency check runs only when the eval covers exactly the training val set
  (`len(sub) == n_val`). Criterion: relative count difference <= 1e-6 and equal category argmax
  (exact equality fails by a few threshold pixels from float noise). On a CPU smoke vs the CUDA
  reference it gave rel. 2.8e-4 (cross-device noise, expected); I added `miou_abs_diff` to the record
  and left the criterion unchanged.
- Training saves `seed*/val_t0.npz` (plain-VGG16 val counts and logits of the chosen checkpoint)
  for that check.
- Evaluation reads out decoders in chunks of 4 crops (memory) while the backbone batch is 16.
- No `torch.use_deterministic_algorithms` (CUDA bilinear backward has no deterministic kernel);
  reproducibility is tested on CPU (ambiguity 8).
- Gate 1's `_per_image_norm` imported from `src/gate1.py` instead of moving it (no edit to gate1).
- `--split test` in `scripts/evaluate_decoder.py` refuses to run without `--allow-test`.
- Drift uses the Gate 1 full-map definition on every 10th clean val crop.
- `|` escaped in the summary.md rule text; numpy "mean of empty slice" warning silenced in the
  F-w class mean (absent classes are NaN by design).
- Smoke result folders are left in `results/` (`train_decoder_iit_aff_smoke_*`,
  `eval_iit_aff_val_clean_main_smokeT0_*`, `..._smokeT2_*`, CPU runs). Delete them if you prefer.
- I ran the test suite while the evaluation was running (shared GPU), which slowed both.

## How to check by hand (Windows, repo root)
1. Feature equality: `PY -m pytest tests/test_features.py -v -s` -> all pass, mps case skipped;
   printed max|diff| = 0.0 for pc1..pc5 on cpu and cuda.
2. Unit tests: `PY -m pytest tests/test_metrics.py tests/test_decoder.py tests/test_baselines.py tests/test_gate2_rule.py tests/test_train_decoder.py -v`
   -> all pass.
3. Oracle: open `results/objmask_iit_aff_val_20261129-153808/metrics.json` -> `miou` 0.4731,
   `n_single_affordance_crops` 667, per-class IoU as in step 3.
4. Training: `results/train_decoder_iit_aff_20261129-154404/train.log` -> 3 seeds, falling
   train loss, best epochs 10 / 9 / 14, val mIoU 0.522 / 0.520 / 0.525.
5. Gate 2: `results/gate2_summary_20261129-184540/summary.md` -> "Gate 2: PASS", the three rule
   rows, the group table (imagenet 47.45 vs oracle 66.31).
6. Re-run the summary from saved files (seconds, no GPU):
   `PY scripts/summarize_gate2.py --eval-run results/eval_iit_aff_val_clean_main_20261129-171033 --objmask-run results/objmask_iit_aff_val_20261129-153808`
   -> a new `results/gate2_summary_<stamp>/` with identical numbers.
7. t = 0 consistency: `metrics.json` of the eval run, key `t0_consistency` -> `"pass": true`,
   `max_abs_count_diff` 1 per seed.

## Files (all uncommitted)
Changed: `CLAUDE.md` (decoder decisions, Gate 2 rule, bootstrap units), `README.md`, `src/analysis.py`.
New: `configs/decoder.json`, `src/{features,metrics,baselines,decoder,train_decoder,evaluate,gate2}.py`,
`scripts/{run_object_mask_baseline,train_decoder,evaluate_decoder,summarize_gate2}.py`,
`tests/test_{features,metrics,baselines,decoder,train_decoder,gate2_rule}.py`, `REPORT_decoder.md`,
result folders listed above (JSON/MD/PNG tracked by git; `*.pt` / `*.npz` / `*.log` git-ignored).

Added after the report (follow-ups):
- `scripts/plot_decoder_predictions.py` + `notebooks/02_decoder_predictions.ipynb`,
  `results/decoder_predictions_20261129-200059/` (pictures of val predictions).
- `scripts/analyze_gate2_groups.py`, `results/gate2_groups_20261129-200317/` (ImageNet vs lab).
- `src/analysis.py` (`bootstrap_unit`, `strata=`), tests in `tests/test_metrics.py`,
  `scripts/bootstrap_units_gate2.py`, `results/gate2_bootstrap_units_20261129-205053/`;
  CLAUDE.md "Metrics": bootstrap units (approved).
- `src/evaluate.py` / `scripts/evaluate_decoder.py`: progress line, `--no-fbw`, `--log-every`;
  speed runs `results/eval_iit_aff_val_clean_main_speed_bs{16,12}_*`.
- UMD: `src/gate2.py` (top-1 optional), `scripts/summarize_gate2.py` (names / label from the training run,
  UMD marked "reported only"; IIT-AFF output checked identical), `scripts/bootstrap_units_gate2.py`
  (UMD tool units), `tests/test_gate2_rule.py` (2 tests without top-1), `scripts/evaluate_decoder.py`
  (UMD split kind in the folder name); UMD result folders listed in the UMD section.
- UMD pictures: `scripts/plot_decoder_predictions.py` reads UMD runs (overview = one seeded frame per val tool;
  IIT-AFF crop selection checked unchanged), `notebooks/03_umd_decoder_predictions.ipynb`,
  `results/decoder_predictions_umd_category_20261129-232949/`, `results/decoder_predictions_umd_novel_20261129-232957/`.
- Quick tests after the follow-ups: `tests/test_{metrics,analysis,gate2_rule,decoder,train_decoder,baselines}.py`
  50 passed (CPU). The full suite was last run before the follow-ups (143 passed, 10 skipped).

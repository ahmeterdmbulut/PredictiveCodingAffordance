# CLAUDE.md
 
Course project for CMPE 58I (Human-Inspired Machine Intelligence, Boğaziçi, Fall 2026).
I want to understand every step, so explain what you do and keep changes small.
 
## Research question
Do Predify-style predictive-coding (PC) dynamics improve part-level affordance
predictions on degraded images, and how does this improvement differ from the
improvement in object-category recognition on the same images?
 
- Affordance = what an object part is for (e.g. knife handle -> grasp, blade -> cut).
- Possible outcomes: affordance-specific gain, generic robustness gain, no gain,
  or feedback suppressing fine part detail. All are valid results. I just want to see the actual result, so never tune toward a desired outcome.
- We do NOT claim that the model "selects between competing actions" or that
  "the brain works like this". Wording: "Predify-style dynamics".
## Design
- Backbone: pretrained PVGG16 from Predify (Choksi et al., 2021), ImageNet.
  Feedforward and feedback weights are FROZEN for the main experiments.
- t = 0 is the plain feedforward pass (must equal standard VGG16 output).
  Evaluate t = 0..10.
- Trained by us: affordance decoder (multi-scale PCoder features ->
  one sigmoid map per affordance) and a linear category read-out on the same
  features. Both trained on CLEAN images at t = 0, then evaluated unchanged at
  every timestep and degradation.
- Decoder decisions (fixed 2026-11-29 before any decoder result; numbers in
  configs/decoder.json): sigmoid per affordance, threshold 0.5 (never tuned);
  loss BCE + per-class soft Dice (1:1, no frequency weights); hypercolumn MLP
  on pc1..pc5 (fixed per-channel standardisation from clean train at t = 0,
  1x1 conv -> 64 per scale, bilinear upsample, sum, ReLU, 1x1 -> K);
  category read-out = linear on valid-weighted mean-pooled pc1..pc5;
  horizontal flip only; AdamW lr 1e-3, wd 1e-4, batch 16, <= 30 epochs,
  best val epoch per head (mIoU / top-1), patience 5. Training uses plain
  VGG16 features (equal to PVGG16 t = 0 reps, tests/test_features.py).
- Datasets: IIT-AFF (main; work on object crops from bounding boxes so that
  affordance and category use the same input) and UMD RGB-D Part Affordance
  (RGB only; category split and novel split). Code must be dataset-agnostic.
- Degradations (TEST images only): gaussian_noise, gaussian_blur, occlusion;
  4 severities + clean, calibrated on validation so category accuracy drops
  roughly 10/25/40/60 % of its clean value.
## Degradation decisions (approved 2026-11-29, before any degraded result)
Calibrated values: configs/degradations.json (FROZEN, approved by the user
2026-11-30; REPORT_degrade.md). Code: src/degrade.py, src/calibration.py.
- Severities s1..s4 (val, t = 0): IIT-AFF noise sigma 0.29, 0.55, 0.79, 1.21;
  blur 1.97, 3.03, 4.08, 5.57 px; occlusion p 0.05, 0.10, 0.15, 0.25.
  UMD (category and novel) noise 0.04, 0.08, 0.14, 0.27; blur 1.37, 1.82,
  2.41, 8.88 px; occlusion 0.07, 0.11, 0.15, 0.21.
- Where: on the normalized 224 tensor, only on `content` pixels (every
  non-padding pixel; `valid` also excludes ignore pixels, so it is not used
  here). Padding stays 0 (ImageNet mean). Metrics still use `valid`.
- gaussian_noise: Gate 1 convention, N(0, sigma) after Normalize, no clamp,
  per-crop CPU generator seeded from uid (seed 0), same eps for every sigma.
- gaussian_blur: sigma in pixels at 224, kernel 2*ceil(3 sigma)+1, separable,
  masked (normalized) blur blur(x*c) / blur(c) with c = content, then pad = 0
  (no grey bleeding in from the padding). Deterministic.
- occlusion: grey (0 after Normalize) 28 x 28 px squares (224/8, one pc4
  cell); patch centre uniform inside content, occluder = patch AND content;
  order seeded from uid (seed 1), patches drawn until content is fully
  covered. Severity = covered content fraction p: first n patches whose
  coverage >= p, so severities are nested. Actual coverage is logged. The fill
  equals the padding colour on purpose ("no information").
- Occluded pixels: target unchanged, occluded pixels stay in the metrics
  (pattern completion); diagnostic counts split into occluded / visible pixels
  (valid & occ, valid & ~occ).
- Calibration: t = 0 (plain VGG16 = PVGG16 t = 0), mean category top-1 over
  the 3 seeds, full val, per dataset (IIT-AFF val; UMD category val). UMD novel
  uses UMD category's severities. Grids: noise sigma 0..2.0 step 0.05, blur
  sigma 0..16 px step 0.5, occlusion p 0..0.9 step 0.05. Target top-1 =
  clean * (1 - d), d = 0.10/0.25/0.40/0.60; linear interpolation between grid
  points, first crossing, 2 decimals. Stop (no silent boundary value) if a
  target is not reached or top-1 rises by > 1 pp after an earlier grid point
  (smaller rises are reported). Affordance mIoU (seed mean, t = 0) is logged at
  every grid point, descriptive only.
- UMD noise s1-s2 (decided 2026-11-30, after the coarse calibration: top-1
  already fell 57.8 -> 45.4 % at the first grid point sigma 0.05): taken from
  a fine grid sigma 0..0.10 step 0.005, same val, t = 0, same rule; s3-s4 stay
  from the 0.05 grid. UMD blur s4 = 8.88 px lies on a plateau (~26 % top-1
  from 3.5 to 8 px); accepted under the rule, stated in the report.
- Equality check for code changes on the eval path (revised 2026-11-30;
  scripts/compare_eval_counts.py): t = 0 counts and category argmax
  identical; t >= 1 relative count difference <= 1e-3 per seed and t,
  |mIoU difference| <= 0.01 pp per seed and t, category argmax mismatch
  <= 0.1 % of all (seed, t >= 1, crop) entries. Reason: the PC steps
  (autograd backward on CUDA) are not bit-reproducible on the GPU; two runs
  of unchanged code differ by ~1e-4 relative at t >= 1. No deterministic mode.
- Recovery-ratio margin: 2 pp absolute (mIoU and top-1 separately); below it
  the recovery ratio is not reported.
- Out of scope here: filter baseline, PC ablations, test-split runs.
## Main experiment decisions (approved 2026-12-04, before any test-split result)
Numbers in configs/experiments.json. Nothing may be run on a test split before
this section is committed. Nothing is chosen on test; these rules do not change
after results (nor after notebook 05).
Runs:
- Test splits: IIT-AFF test (4,279 crops), UMD category test (4,678), UMD novel
  test (2,661). t = 0..10. Every pass reads out all 3 decoder seeds and the
  category heads from the same reps. Main model (fixed + PCoderN) does NOT run
  fully on val; only a smoke (first 256 val crops).
- main: clean + 3 kinds x s1..s4 (13 conditions), all three test splits;
  weighted F-beta at t = 0 and 10.
- Controls, in priority order (cut from the end if time runs out; a job starts
  only if its estimated end is before 2026-12-10 23:59), each on clean + every
  kind's s2, all three test splits, F-beta off:
  1. alpha0: erm1..5 = 0.
  2. lambda0: fbm1..5 = 0, beta stays 0.8, so the memory term becomes 0.2
     (upstream update rule, predify/modules/base.py L119, PCoderN L245).
  3. shuffled: elements of each pmodule weight and bias tensor permuted within
     that tensor (seed 0).
  4. random: pmodules re-initialised with PyTorch's default ConvTranspose2d
     init (seed 0).
  5. filter (t = 0, plain VGG16 = PVGG16 t = 0): noise -> masked Gaussian blur,
     sigma 0..3 px step 0.25; blur -> masked unsharp mask x + a (x - blur_s(x)),
     s in {1, 2, 4} px, a 0..3 step 0.25; only on content, pad = 0. Grid
     includes "no filter". Chosen on each split's own val (UMD novel: novel
     val, mIoU only), t = 0, seed mean, per (split, kind, severity), separately
     for mIoU and top-1; ties -> weakest filter. Noise and blur s1..s4;
     occlusion n/a. Chosen values go to configs/filters.json and are shown to
     the user before the test run.
  6. supervised (optional): pmodules trained with task loss (affordance +
     category of the frozen seed-0 heads at t = T = 4) on clean train crops.
     Runs only if 1-5 are done and time is left; else reported as not done
     (degradations are test-only, so the clean training signal is weak).
     Details (approved 2026-12-06, after controls 1-5 and 7, before any
     supervised result; answers the proposal feedback "learned vs other
     recurrent feedback" only partly: same update rule, other objective):
     init = ImageNet feedback weights; loss at t = 4 = affordance loss of the
     frozen seed-0 decoder (BCE + Dice 1:1) + category CE (1:1; UMD novel:
     affordance only); upstream build_graph = True path, error gradient grd
     treated as a constant (no create_graph, predify/modules/base.py L124-130,
     L255-); optimizer as target_fb (SGD lr 1e-3, wd 5e-4, not tuned);
     OFFICIAL sqrt(C) in training and eval (the dynamics are trained with it);
     best epoch by clean val task loss at t = 4, epoch 0 = ImageNet weights
     included; <= 10 epochs, patience 5, seed 0, horizontal flip; batch size
     from GPU memory (smoke), lr unchanged. If the smoke-measured time for all
     three splits exceeds 30 h, max epochs is lowered (time only). Eval like
     controls 1-4. Seed 0's heads were used in training (stated in the report).
  7. target_fb: pmodules fine-tuned from the ImageNet feedback weights with
     Predify's reconstruction loss (pmodule_n(rep_n) -> rep_(n-1), pc1 -> input;
     MSE) on t = 0 reps of clean train crops, one per split, seed 0, best val
     loss, patience 5; optimizer / lr from the upstream training code (cite
     file and line). sqrt(C) recomputed with the official procedure
     (calibrate_c_sqrt: CPU, seed 0, cuDNN off) on 16 seeded train crops of
     that split, saved to its own file.
- Controls 1-4 keep the official sqrt(C). t = 0 does not depend on feedback
  (rep = ff), so every variant's t = 0 counts must equal main's exactly
  (checked for every run).
Analysis:
- Seeds: mIoU from per-crop seed-mean counts (as Gate 2); top-1 = per-crop
  seed-mean correctness. Seed std reported.
- Gain = m(10) - m(0) (primary). Best t = argmax over t = 1..10 on test (seed
  mean): separate row, marked "optimistic".
- Bootstrap: units and strata from "Metrics"; paired; 10,000 resamples, seed 0,
  95 % percentile CI; number of units with every CI. mIoU, top-1 and both R
  use the SAME draws (grouped top-1 bootstrap, with a hand-checkable test).
- Recovery ratio R = [m(10) - m(0)] / [m(0, clean) - m(0, degraded)] per metric;
  not reported if the full-split denominator is < 2 pp.
- R_aff - R_cat: both R computed in every bootstrap resample from the same
  units; percentile CI of the difference. Not reported unless both
  denominators are >= 2 pp. Resamples with a denominator <= 0 are excluded and
  their number reported; if more than 5 % of resamples have an undefined R,
  that condition's R CI (and R-difference CI) is not reported. UMD novel has
  no category -> no difference.
- Outcome labels: main model, whole test split, each degraded condition only
  (no subgroups, no controls). mIoU gain CI < 0 -> "PC lowers mIoU"; CI
  contains 0 -> "no gain"; CI > 0 and a denominator < 2 pp -> "gain, ratio
  comparison not possible"; CI > 0 and R_aff - R_cat CI > 0 ->
  "affordance-specific"; contains 0 -> "generic robustness"; < 0 ->
  "affordance gains less than category". UMD novel: CI > 0 -> "gain, no
  category". "Feedback suppresses detail" is argued only in the text, only if
  the drift and part-size diagnostics support it. No multiple-comparison
  correction; the report says so.
- Breakdowns (descriptive, with CIs, no labels): IIT-AFF imagenet / lab; lab
  test crops by session origin (train sessions 1,493 / val sessions 495,
  aggregate only); occlusion occluded (valid & occ) / visible (valid & ~occ);
  part size.
- Part size: part share = gt pixels / valid pixels of (crop, affordance);
  small if below that affordance's median share on the same split's val
  (definition of scripts/analyze_degradations.py L118-121). TP, FN, and FP of a
  class present in the crop count to that part's group; FP of a class absent
  from the crop go to a separate "absent" row (FP pixel count only).
- Oracle: per test split, clean t = 0 decoder - oracle mIoU with unit-bootstrap
  CI at the top of the tables. If its lower bound is not > 0, that split's
  gains are called "affordance-map mIoU", never "part-level". Every condition
  also shows the oracle line and the gain of the silhouette-restricted decoder
  (counts_sil). Note that Gate 2 (a) did not hold on UMD val.
- Per-class IoU / F1 and weighted F-beta: secondary, descriptive.

## Data decisions (FROZEN 2026-11-29, from labels only, before any model results)
Evidence and options: notebooks/01_data_inspection.ipynb, section G. Numbers
the code needs (margin, seeds, split files) go to configs/.
- Data folders: data/IIT_Affordances_2017/, data/part-affordance-dataset/
  (UMD tools), data/part-affordance-clutter/ (UMD clutter).
- Crop: IIT-AFF box clipped to the image + 10 % of box size per side (clipped
  again); UMD has no boxes -> same rule on the tight box around labelled pixels
  (both use ground-truth localisation). Labels outside the crop are dropped.
- Resize: keep aspect ratio, pad to square, resize to 224. Image pad = ImageNet
  mean (0 after Normalize), mask pad = ignore; masks nearest-neighbour.
  Differs from Gate 1's Resize + CenterCrop on purpose: CenterCrop would cut
  off the ends of elongated objects (blades, handles).
- Overlaps (IIT-AFF, no instance ids): every labelled pixel in the crop is
  target; category label = the box's object. For overlapping crops the
  affordance target can therefore include parts of neighbouring objects, while
  the category label is the box's object only (stated in the report).
- Drop from all splits (report counts): 11 IIT-AFF images without labels, 196
  boxes without labelled pixels, 32 images with >25 % of labels outside boxes.
- IIT-AFF split: test = official test.txt. Train/val from train_and_val.txt:
  ImageNet photos (ILSVRC*, n########_*) keep the official val.txt; lab frames
  (NN_*, imgNN_*) go to val by whole recording session (seeded, ~28 % of lab
  frames, every object class present), saved once in configs/ and checked by a
  test. Reason: neighbouring near-identical frames of one session are spread
  over the official train/val/test. Report ImageNet photos and lab frames
  separately (also covers ImageNet images the backbone may have seen).
- IIT-AFF test session leak (accepted, measured 2026-11-29 from the split file,
  before any model results): all 77 lab sessions also appear in test. Lab test
  crops are therefore also reported by session origin: train sessions (1,493
  crops) vs val sessions (495 crops, 181 images; not used for decoder training,
  but used for calibration, so "not trained on", not "unseen"). Aggregate only,
  no per-class breakdown (tvm: 10 crops).
- UMD: only gt_type == "manual" frames (9,632 tools, 290 clutter; not "every
  3rd frame" everywhere). label.mat only (label_rank unused). -1 (clutter) =
  ignore. category_split side 1 = train (assumption); UMD val = 1 tool per
  category from the train side where it has >= 2 tools. Novel split:
  affordance only (no category read-out). Clutter: not used for now.
- Labels: each dataset keeps its own set (IIT-AFF 9 affordances, UMD 7), no
  merging. Label ids differ (IIT grasp = 5, UMD grasp = 1). Class weighting is
  decided in the decoder module.
- Small vs large part = per-affordance threshold (that affordance's median part
  share of the crop on val). Part = pixels of one affordance in one crop.
- Object-mask baseline = oracle silhouette: object extent = union of the crop's
  labelled pixels; each affordance of the object is predicted over all of it.
## PC hyperparameters (beta = ffm, lambda = fbm, alpha = erm)
- Candidate sets: (a) fixed set from Choksi 2021 Sec. 2.2: beta = 0.8,
  lambda = 0.1, alpha = 0.01; (b) PVGG16 tuned set from Appendix A.7 Table S2.
  (Upstream code disagrees with itself: PVGG16SeparateHP defaults, get_model()
  overrides and the mce script all use different values - do not trust them.)
- FROZEN (decided after Gate 1, 2026-11-21, before any IIT-AFF/UMD data):
  all affordance experiments use the fixed set + PCoderN (official C_sqrt).
  The tuned set is only an optional sensitivity analysis.
- Gradient scaling: the paper (App. A.4) describes scaled error gradients, but
  predify2021's pvgg16_shared.py uses plain PCoder while config_PVGG16.toml sets
  gradient_scaling = true (PCoderN). Both were tested in Gate 1: both reproduce
  the paper and give almost the same accuracy (max 0.25 pp apart), because the
  alpha term is tiny in both (||alpha*scale*grad|| / ||beta*ff|| ~ 1e-4..3e-3
  for PCoderN, ~1e-9..1e-7 for PCoder; results/gate1_pc_terms_20261121-075459).
  So the gain comes from the feedback and memory terms; expect the alpha = 0
  ablation to be close to the full model. PCoderN is kept (implements App. A.4).
- Hyperparameters are float32 (MPS has no float64; upstream set_hyperparams()
  uses float64).
- PCoderN sqrt(C) is fixed, never calibrated at runtime: build_pvgg16 loads it
  from configs/pcoder_c_sqrt.json (scripts/calibrate_c_sqrt.py: CPU, seed 0,
  cuDNN off). Upstream runtime calibration counts changed cells with exact !=
  (predify/modules/base.py L185-220); on CUDA, cuDNN float noise inflates it
  (pc1 ~340 instead of sqrt(75)). pc1's C = 75 for any input; for pc2-pc5 the
  measured C depends on the calibration input because each feedback pmodule
  ends in a ReLU. The file holds the official values (generated 2026-11-20,
  before Gate 1), calibrated on real ImageNet images to match upstream use:
  the 16 val images in configs/imagenet_val_c_sqrt_subset.json (val_id 1..16,
  first by original filename; --input imagenet). C_sqrt = 8.660 (sqrt 75),
  66.950, 125.134, 168.784, 221.533. Do not regenerate them.
- ImageNet val: HF ILSVRC/imagenet-1k (parquet, revision 49e2ee26), labels in
  torchvision order (plain VGG16 top-1 69.5 % on 200 Gate 1 images). Fixed
  subsets in configs/ (src/imagenet_val.py, scripts/prepare_imagenet_val.py):
  c_sqrt calibration (16) and Gate 1 (2 per class = 2,000, seed 0, disjoint).
- If Gate 1 fails to reproduce the paper, test runtime-calibrated CUDA C values
  as a diagnostic only.
- Feature drift: log per-PCoder ||rep(t) - rep(0)|| / ||rep(0)|| on clean val
  images at every timestep, to separate "feedback suppresses detail" from
  "decoder sees off-distribution features".
## Metrics
- Primary: mIoU excluding background and per-class F1. Accumulate TP/FP/FN over
  the whole test set per class, then compute (no per-image averaging).
- Secondary: weighted F1 (F-beta-w, beta = 1), for comparison with literature.
- Category: top-1 accuracy.
- Ignore pixels (padding, UMD -1) are excluded from the loss and all metrics.
- Recovery ratio = [m(T) - m(0)] / [m(0, clean) - m(0, degraded)], reported
  only when the degradation loss exceeds a margin fixed on validation.
- Break results down by part size (small vs large parts).
- 3 decoder seeds; bootstrap confidence intervals over test images.
- Bootstrap units (approved 2026-11-29, after Gate 2; applies to all later
  analyses, not to the Gate 2 rule): IIT-AFF lab frames = recording session,
  IIT-AFF ImageNet photos = image (stem), UMD = tool (all frames of one
  physical tool). Resample units within strata: IIT-AFF imagenet and lab
  separately; UMD one stratum. Paired (same units for both conditions), mIoU
  from summed counts (src.analysis.bootstrap_unit, strata=). Top-1 uses the
  same units (grouped top-1 bootstrap still to be written). Report the number
  of units with every CI; few units (20 lab sessions in IIT val, 8-51 UMD
  tools) make the percentile CI approximate. Reason: near-identical frames of
  one session / tool are not independent (image-level CI of Gate 2 (a) was
  [+3.52, +6.27] pp, session-level stratified [+0.75, +7.15],
  results/gate2_bootstrap_units_20261129-205053).
## Baselines and controls (all run with the same number of timesteps)
1. t = 0 (no PC) - main baseline.
2. Random and shuffled feedback weights - sanity check only.
3. Filter baseline: denoise/sharpen the degraded image, then t = 0.
4. Predify ablations: alpha = 0 (no error correction), lambda = 0 (no feedback).
5. Supervised feedback: same deconv pathways trained with task loss instead of
   reconstruction.
6. Feedback retrained on the target dataset vs ImageNet feedback (ablation).
7. Object-mask baseline: predict each affordance as the whole object extent.
8. Positive control: reproduce Predify's Gaussian-noise gain on ImageNet
   classification.
Optional if time: PEfficientNetB0; CORnet-S as an external recurrent reference.
## Gates
- Gate 1: Predify weights load and the Gaussian-noise gain reproduces.
  If not -> Plan B2: small 3-layer CNN with PC dynamics (Alamia et al., 2021).
  Target: Choksi 2021 Table S4, PVGG16 top-1, t = 0 -> t = 15:
  sigma 0: 71.63 -> 71.47; 0.5: 35.61 -> 38.59; 0.75: 16.69 -> 18.46;
  1.0: 5.59 -> 7.05. Pass if t = 0 accuracies are close and the gain has the
  same sign and rough size. The positive control runs t = 0..15 (affordance
  experiments stay t = 0..10).
  Table S4 / Fig. 2a were produced with the "fixed" set (App. A.7), so the
  primary Gate 1 comparison uses the fixed set. The tuned set was tuned on
  sigma = 0.5 Gaussian noise, which is in-sample for it.
  PCoderN implements App. A.4 (gradient x K/sqrt(C), batch-size independent);
  plain PCoder makes the error step negligible (~B*K/sqrt(C) smaller) and
  batch-size dependent.
  Preprocessing: Resize(224) + CenterCrop(224) + ImageNet Normalize, as in
  Predify (calculate_corr_dists.py L75-79), not torchvision's 256 -> 224.
  Noise convention (predify2021 manifold_projection/calculate_corr_dists.py
  L75-79, L128, commit e9684141): N(0, sigma) added AFTER ImageNet Normalize
  (normalized-image units), no clamping. Indirect evidence: the repo has no
  Gaussian-noise accuracy script. Use our own seeded generator (upstream
  reseeds the global RNG every batch).
  Pass rule (fixed 2026-11-20 before the run, src/gate1.check_pass_rule):
  (a) |acc(0) - paper(0)| <= 3 pp at every sigma; (b) sigma 0.5: gain CI lower
  bound > 0 and gain in [0.5x, 2x] of +2.98 pp; (c) sigma 0.75, 1.0: gain > 0;
  (d) sigma 0: |gain| <= 1 pp.
  RESULT: Gate 1 PASSED (2026-11-21) for fixed + PCoderN, 2,000 images:
  t = 0 -> 15: 70.90 -> 71.05; 34.75 -> 37.15 (+2.40, CI [+1.40, +3.40]);
  15.10 -> 17.60; 4.65 -> 6.05. All four rules pass
  (results/gate1_summary_20261121-075640). Clean-image feature drift at t = 15:
  pc1..pc5 = 0.04, 0.08, 0.12, 0.17, 0.14 (settles by t ~ 5).
- Gate 2 (rule fixed 2026-11-29 before any decoder result, src/gate2.py).
  IIT-AFF val, clean, fixed + PCoderN, 3 decoder seeds, threshold 0.5, mIoU
  excluding background:
  (a) part-level information: mean over seeds of mIoU(t = 0) > object-mask
  oracle mIoU, AND paired bootstrap 95 % CI of (decoder - oracle) mIoU has
  lower bound > 0 (resample whole images by stem, mIoU from summed counts,
  decoder counts = seed mean per crop). No fixed margin. Diagnostic only:
  decoder mIoU with predictions restricted to the oracle silhouette.
  (b) seeds agree: std over seeds (ddof 1) of mIoU(t = 0) <= 1.0 pp and of
  category top-1(t = 0) <= 1.0 pp.
  (c) clean stability, reported but NOT a Plan B1 trigger:
  |mean mIoU(10) - mean mIoU(0)| <= 2.0 pp, every seed <= 3.0 pp, top-1
  <= 2.0 pp. If (c) fails: stop and report with drift log and per-layer
  analysis (may be a finding, e.g. feedback suppresses fine detail).
  Only (a) and (b) decide: if either fails -> Plan B1: image-level
  multi-label affordance prediction (mAP). Gate 2 is decided on IIT-AFF val;
  UMD gets the same numbers reported.
## Environment
- Develop on MacBook (Apple Silicon: mps or cpu); synced through git (push on
  Mac, pull and run on Windows). All real experiments (anything reported) run
  on the Windows machine with the RTX 3060 (6 GB, cuda) only.
- Device-agnostic: pick cuda > mps > cpu automatically, overridable. No hardcoded
  .cuda(). Use pathlib, no Linux-only shell assumptions.
- PC error correction needs autograd at inference: watch GPU memory, start with
  small batches. One PC step costs ~8x a plain VGG16 forward pass; t = 0 itself
  costs about one PC step (it also computes each PCoder's prediction and error
  gradient, predify/modules/base.py L124-130, PCoderN L255-). Default batch
  size on the 3060 (6 GB): 16 (32 exceeds 6 GB and spills into shared memory,
  ~7x slower).
- Compute rule: one backbone pass per (image, condition, PC variant); all
  decoder seeds are read out from the same pass.
- Predify repos live in external/ (git-ignored). Do not edit them; wrap them in
  src/. Record the commit hash used in README.
- Data in data/, weights in weights/, both git-ignored. Paths come from configs/.
## Repo layout
configs/   experiment and path configs (json)
src/       modules (load_predify, datasets, degrade, decoder, train_decoder,
           evaluate, baselines, analysis)
notebooks/ visual checks
results/   one folder per run: config + metrics + figures
notes.md   my own notes (do not edit unless asked)
 
## Working rules
- One module per task. Plan first, then implement, then show me how to verify it.
- Keep functions small, typed and commented, but not overly-commented.  State tensor shapes in comments.
- Fixed seeds everywhere. Every run saves its config next to its results.
- Every script has an `if __name__ == "__main__":` guard (DataLoader workers
  use spawn on both macOS and Windows).
- Never choose hyperparameters, timesteps or thresholds on the test set. Use a
  validation split held out from training (see "Data decisions" for IIT-AFF
  and UMD).
- Add a small, hand-checkable test for every metric.
- When unsure about Predify internals, read the code in external/ and cite the
  file and line instead of guessing.
## Key references
- Choksi et al. 2021, Predify, arXiv:2106.02749 (Eq. 2, Sec. 2.2, Appendix A.1-A.2,
  A.4, A.7 Table S2, Table S4).
- Alamia et al. 2021, feedback and predictive coding, arXiv:2106.04225.
- Tang et al. 2018, recurrent pattern completion, arXiv:1706.02240.
- Nguyen et al. 2017, IIT-AFF; Myers et al. 2015, UMD Part Affordance.
 
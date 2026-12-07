# Report: main experiment and controls (test splits, 2026-12-04 .. 2026-12-07)

Rules: CLAUDE.md "Main experiment decisions" (approved 2026-12-04, committed before any test run;
supervised details approved 2026-12-06, committed before any supervised test run). Numbers:
configs/experiments.json, configs/degradations.json, configs/filters.json. Nothing was chosen on test.
All numbers are percentage points (pp) unless stated; CIs are paired unit-bootstrap 95 % percentile CIs
(10,000 resamples, seed 0, units and strata from CLAUDE.md "Metrics"). No multiple-comparison correction.

**Status (2026-12-07): all planned runs done.** Main model on all 13 conditions x 3 test splits; controls
1-7 on clean + every kind's s2 (filter: noise and blur s1..s4). Every control run passed the t = 0
equality check against the main model (t = 0 counts identical). Not done: PEfficientNetB0, CORnet-S,
Tang 2018-style recurrent baseline (optional / out of time).

Sources:
- Main analysis: `results/main_analysis_iit_aff_test_20261204-110008/`,
  `results/main_analysis_umd_category_test_20261206-000046/`, `results/main_analysis_umd_novel_test_20261206-000054/`
  (`tables.md`, `summary.json`; `scripts/analyze_main.py`).
- Controls: `results/controls_analysis_20261207-101549/` (`scripts/analyze_controls.py`, same bootstrap draws as
  the main analysis, so the main model's CIs are identical in both).
- Notebooks: 05_pc_dynamics (val, descriptive), 06_filters.

## 1. Setup in one paragraph
PVGG16 (Predify, ImageNet weights, fixed hyperparameters beta 0.8 / lambda 0.1 / alpha 0.01, PCoderN with
the official sqrt(C)), frozen. Affordance decoder (3 seeds) and linear category read-out trained on clean
train crops at t = 0, evaluated unchanged at t = 0..10. Gain = m(10) - m(0). Recovery ratio
R = gain / [m(0, clean) - m(0, degraded)]; R_aff - R_cat only when both denominators are >= 2 pp.

| split | crops | units | clean mIoU t=0 | clean top-1 t=0 | decoder - oracle (clean, t=0) | wording |
|---|---|---|---|---|---|---|
| IIT-AFF test | 4,279 | 2,016 | 58.99 | 93.15 | +13.73 [+10.79, +15.96] | part-level |
| UMD category test | 4,678 | 51 | 53.94 | 68.18 | +1.12 [-7.02, +8.98] | affordance-map mIoU |
| UMD novel test | 2,661 | 29 | 38.89 | - | -19.17 [-25.42, -14.83] | affordance-map mIoU |

On UMD the decoder does not beat the object-mask oracle, so UMD gains are not called "part-level".

## 2. Main model: outcome labels (whole split, t = 0 -> 10)

### IIT-AFF
| condition | mIoU gain [CI] | top-1 gain [CI] | R_aff - R_cat [CI] | label |
|---|---|---|---|---|
| clean | +0.07 [-0.02, +0.17] | -0.10 [-0.30, +0.11] | - | - |
| noise s1 | +1.79 [+1.64, +1.94] | -0.96 [-1.48, -0.45] | +0.18 [+0.14, +0.24] | affordance-specific |
| noise s2 | +1.97 [+1.84, +2.09] | -1.02 [-1.76, -0.29] | +0.10 [+0.07, +0.13] | affordance-specific |
| noise s3 | +1.43 [+1.32, +1.54] | -0.65 [-1.48, +0.14] | +0.05 [+0.03, +0.07] | affordance-specific |
| noise s4 | +0.26 [+0.19, +0.32] | +0.56 [-0.16, +1.29] | -0.00 [-0.02, +0.01] | generic robustness |
| blur s1 | -0.40 [-0.53, -0.26] | -0.02 [-0.27, +0.24] | -0.03 [-0.06, +0.01] | PC lowers mIoU |
| blur s2 | -0.47 [-0.57, -0.36] | -0.06 [-0.45, +0.32] | -0.02 [-0.03, +0.00] | PC lowers mIoU |
| blur s3 | -0.43 [-0.54, -0.30] | +0.19 [-0.15, +0.54] | -0.02 [-0.03, -0.01] | PC lowers mIoU |
| blur s4 | -0.12 [-0.22, -0.03] | -0.02 [-0.35, +0.30] | -0.00 [-0.01, +0.00] | PC lowers mIoU |
| occlusion s1 | +0.40 [+0.31, +0.49] | -0.05 [-0.39, +0.28] | +0.04 [+0.00, +0.09] | affordance-specific |
| occlusion s2 | +0.40 [+0.33, +0.48] | +0.56 [+0.13, +1.01] | -0.00 [-0.03, +0.02] | generic robustness |
| occlusion s3 | +0.40 [+0.33, +0.48] | +0.41 [+0.08, +0.75] | +0.00 [-0.00, +0.01] | generic robustness |
| occlusion s4 | +0.33 [+0.27, +0.40] | +0.52 [+0.15, +0.90] | +0.00 [-0.01, +0.01] | generic robustness |

"Affordance-specific" under noise comes with a category LOSS (top-1 falls), and the ratios are small
(R_aff <= 0.10: PC recovers at most ~10 % of what the degradation took). The occlusion s1 label rests on a
CI lower bound of +0.00.

### UMD category
| condition | mIoU gain [CI] | top-1 gain [CI] | R_aff - R_cat [CI] | label |
|---|---|---|---|---|
| clean | -0.11 [-0.55, +0.38] | -0.67 [-1.62, +0.41] | - | - |
| noise s1 | +0.49 [+0.01, +1.09] | +0.42 [-1.71, +2.50] | - (mIoU drop < 2 pp) | gain, ratio comparison not possible |
| noise s2 | +0.92 [+0.38, +1.56] | +1.71 [-0.25, +3.68] | +0.06 [-0.05, +0.20] | generic robustness |
| noise s3 | +1.55 [+1.01, +2.10] | +3.38 [+1.53, +5.42] | +0.02 [-0.07, +0.09] | generic robustness |
| noise s4 | +2.33 [+1.80, +2.82] | +5.12 [+2.51, +8.19] | +0.00 [-0.06, +0.06] | generic robustness |
| blur s1 | -0.42 [-0.78, -0.03] | -1.19 [-2.42, -0.16] | -0.00 [-0.17, +0.16] | PC lowers mIoU |
| blur s2 | -0.38 [-0.69, +0.00] | -0.43 [-1.59, +0.59] | -0.03 [-0.10, +0.05] | no gain |
| blur s3 | -0.15 [-0.47, +0.25] | +0.66 [-0.53, +2.13] | -0.04 [-0.10, +0.01] | no gain |
| blur s4 | +0.25 [+0.07, +0.43] | +0.88 [+0.02, +1.88] | -0.01 [-0.04, +0.01] | generic robustness |
| occlusion s1 | +0.49 [+0.19, +0.80] | +2.12 [+0.51, +3.87] | -0.11 [-0.21, -0.01] | affordance gains less than category |
| occlusion s2 | +0.64 [+0.34, +0.92] | +3.96 [+2.09, +5.90] | -0.11 [-0.17, -0.06] | affordance gains less than category |
| occlusion s3 | +0.65 [+0.36, +0.92] | +4.18 [+2.29, +6.09] | -0.08 [-0.13, -0.04] | affordance gains less than category |
| occlusion s4 | +0.62 [+0.36, +0.87] | +2.51 [+0.76, +4.41] | -0.03 [-0.07, +0.00] | generic robustness |

Only 51 tools: top-1 CIs are wide and approximate.

### UMD novel (affordance only)
| condition | mIoU gain [CI] | label |
|---|---|---|
| clean | +0.43 [+0.05, +0.79] | - |
| noise s1..s4 | +0.68, +0.94, +1.57, +1.62 (all CIs > 0) | gain, no category |
| blur s1..s4 | +0.29, +0.24, +0.09, +0.13 (all CIs contain 0) | no gain |
| occlusion s1..s4 | +0.53, +0.55, +0.52, +0.51 (all CIs > 0) | gain, no category |

### Summary across splits
- **Noise:** small mIoU gains on every split (+0.3 to +2.3). On IIT-AFF they come with a small category
  loss ("affordance-specific"); on UMD category, top-1 gains about as much in R ("generic robustness").
- **Blur:** no gain or a small loss (IIT-AFF: PC lowers mIoU at every severity).
- **Occlusion:** small, very stable mIoU gains (+0.3 to +0.65) at every severity and split; on UMD
  category the category read-out gains relatively more.
- Clean images: mIoU changes by at most +-0.5; top-1 by at most -0.67 (UMD category, CI contains 0).
- Gains are small relative to the degradation: R_aff <= 0.33 everywhere, mostly <= 0.10.

## 3. Breakdowns (descriptive, no labels; IIT-AFF unless stated)
- **ImageNet photos vs lab frames:** the blur loss is a lab effect. Blur s2: imagenet +0.12 [+0.02, +0.21],
  lab -1.14 [-1.30, -0.93]. Clean: imagenet +0.35, lab -0.29. Noise gains are larger on lab frames
  (s1: +2.29 vs +1.13).
- **Lab by session origin:** train sessions vs val sessions give the same sign everywhere; val-session CIs
  are wide (20 sessions).
- **Part size:** under noise small and large parts gain about equally on IIT-AFF (s2: +1.83 vs +1.91);
  on UMD category small parts gain more (s2: +1.02 vs +0.25). Under blur, IIT-AFF small parts lose more
  (s1: -0.89 vs -0.32); on UMD category the loss is in large parts.
- **Occluded vs visible pixels:** occluded pixels gain more on IIT-AFF (s1: +0.70 vs +0.36) and UMD
  category (s1: +1.09 vs +0.32); on UMD novel both about equal. Consistent with some pattern completion,
  but the effect is small.
- **Silhouette-restricted decoder:** gains are almost the same as the unrestricted decoder, i.e. the
  changes are inside the object, not at its border.

## 4. Controls (clean + every kind's s2, t = 0 -> 10)
`vs main` = variant m(10) - main m(10); every variant's t = 0 equals main's, so this is also the gain
difference. Selected rows (mIoU unless stated; full tables in the controls analysis).

| control | IIT-AFF noise s2 | IIT-AFF blur s2 | IIT-AFF occl. s2 | UMD cat noise s2 | UMD novel noise s2 | what it shows |
|---|---|---|---|---|---|---|
| main (gain) | +1.97 | -0.47 | +0.40 | +0.92 | +0.94 | |
| 1. alpha0 (vs main) | +0.02 | -0.01 | +0.01 | +0.01 | +0.01 | error-correction term contributes ~nothing (as in Gate 1) |
| 2. lambda0 (vs main) | -1.99 | +0.46 | -0.40 | -0.92 | -0.95 | gain = 0 without the feedback term: the whole effect is feedback |
| 3. shuffled (vs main) | -5.06 | -6.32 | -2.00 | -1.40 | -0.84 | wrong feedback damages the network (clean too: -2.3 mIoU, -2.9 top-1 on IIT) |
| 4. random (vs main) | -4.77 | -5.74 | -1.90 | -1.11 | -0.87 | same as shuffled |
| 7. target_fb (vs main) | +0.23 | -0.05 | -0.04 | -0.04 | +0.15 | retraining feedback on the target data changes little |
| 6. supervised (vs main) | -1.12 | -3.91 | -5.24 | -2.48 | -2.30 | task-trained feedback lowers mIoU (section 5) |

Shuffled / random also drop IIT-AFF top-1 strongly (noise s2: -10.7 / -10.3). So "learned feedback beats
random feedback" mainly shows that random feedback hurts; it does not by itself show that Predify-style
dynamics beat other recurrent mechanisms (professor's proposal feedback, point 5).

### Filter baseline (control 5, t = 0 on the filtered image, chosen on each split's val)
The filter beats PC almost everywhere. IIT-AFF mIoU: noise s1..s4 filter gain +6.91 / +11.83 / +14.68 /
+14.02 vs PC +1.79 / +1.97 / +1.43 / +0.26; blur s1..s4 filter +5.11 / +9.09 / +9.86 / +9.49 vs PC -0.40 /
-0.47 / -0.43 / -0.12. Top-1 likewise (filter +4 to +21). The only conditions where filter - PC has a CI
containing 0 are mild ones: UMD category noise s1 (mIoU +0.05 [-1.12, +1.32]), noise s2 (+1.62
[-0.13, +3.65]), UMD novel noise s1 (-0.20 [-1.11, +0.44]) and s2 (+0.60 [-0.24, +1.13]), and some UMD
top-1 rows with very wide CIs.
Caveat: the filter is told the degradation kind and severity (chosen per condition on val); PC is not.
Several selected unsharp amounts lie at the grid edge (a = 3.0, the maximum), so a wider grid could make
the filter even stronger. Occlusion has no filter.

## 5. Supervised feedback (control 6)
Same update rule, other objective: pmodules trained with the frozen seed-0 heads' task loss at t = 4 on
clean train crops (details in CLAUDE.md). Training: batch 4, ~0.27 s/image, 10 epochs per split
(IIT-AFF 7.4 h, UMD category 3.7 h, UMD novel 5.4 h). Best epoch by clean val task loss: IIT-AFF 10,
UMD category 7, UMD novel 10 (val loss still falling at epoch 10 on two splits: not converged).

| | IIT-AFF mIoU | IIT-AFF top-1 | UMD cat mIoU | UMD cat top-1 | UMD novel mIoU |
|---|---|---|---|---|---|
| clean gain | -5.46 [-5.98, -4.91] | +0.19 [-0.36, +0.75] | -5.19 [-7.42, -2.37] | +0.13 [-10.08, +10.78] | -5.28 [-7.60, -2.35] |
| noise s2 gain | +0.85 [+0.46, +1.28] | +2.86 [+1.43, +4.34] | -1.57 [-2.85, +0.22] | +6.33 [+1.11, +12.75] | -1.36 [-2.88, -0.03] |
| blur s2 gain | -4.38 [-4.94, -3.76] | -5.10 [-6.30, -3.96] | -9.95 [-13.10, -6.58] | +9.04 [-0.48, +18.98] | -6.62 [-9.02, -3.15] |
| occlusion s2 gain | -4.83 [-5.24, -4.38] | +2.06 [+1.07, +3.07] | -1.37 [-2.89, +0.58] | -4.76 [-14.25, +5.01] | -3.53 [-5.22, -1.57] |

- mIoU falls step by step from t = 1 (IIT-AFF clean: 59.0 -> 57.9 -> ... -> 53.5 at t = 10), already at
  t = 4, the training timestep.
- IIT-AFF top-1 under noise and occlusion improves more than with the main model (+3.88 and +1.50 vs main).
- The val task loss did fall, but almost only through the soft Dice term (IIT-AFF 0.735 -> 0.563, UMD
  novel 0.721 -> 0.335) while BCE roughly doubled (IIT-AFF 0.084 -> 0.127) and the category CE did not
  change (0.373 -> 0.386). A likely (untested) explanation is a loss-metric mismatch: the feedback learned to
  shift the soft maps so that soft Dice falls, which hurts the thresholded (0.5) IoU.
- Caveats: pcoder1's pmodule gets no gradient on the upstream graph path (error gradient is a constant)
  and keeps its ImageNet weights (tested); seed 0's heads were used in training, the evaluation reads out
  all 3 seeds; trained at T = 4, evaluated at T = 10; training only on clean images (degradations are
  test-only), so the training signal says nothing about robustness.
- Reading: with the same update rule, a different objective removes the affordance gain. This answers the
  professor's point 5 only partly (same recurrent mechanism, other objective; no other recurrent model).

## 6. Incidents and decisions taken during the runs
- **Windows Update reboot (night of 2026-12-04/05):** the machine restarted at 05:22 during the main
  queue. The queue resumes and skips finished runs; before resuming, the 256-crop val smoke was rerun and
  matched the earlier one (t = 0 identical, t >= 1 within the equality criterion). Updates were then
  paused until 2026-12-11.
- **Checker crash (control chain, 06:47):** `scripts/compare_eval_counts.py` also compared the category
  output, which UMD novel does not have, and crashed. One-line fix (skip the category comparison when
  absent); the experiment code was not touched; ~26 min GPU time lost; the check of the interrupted step was rerun
  after the fix and passed.
- **target_fb did not converge:** best epoch = 30 (the maximum) on all three splits; reported as
  "fine-tuned for 30 epochs", not "converged".
- **Supervised batch size 4** (chosen from GPU memory in the smoke run, lr unchanged); the supervised test
  evals waited automatically until the decision commit (ac5c33e) existed.
- No result was used to change any rule; no test result was used to choose anything.

## 7. Limitations (for the report)
- Effects are small (mostly < 2 pp mIoU) and R is small; labels are per condition without
  multiple-comparison correction.
- UMD: few units (51 / 29 tools), wide CIs; decoder not better than the oracle silhouette -> no
  "part-level" claim on UMD.
- IIT-AFF lab test frames share recording sessions with train / val (session leak, reported by origin).
- Filter baseline has oracle knowledge of the degradation; PC has none.
- No external recurrent baseline (CORnet-S, Tang 2018) and no PEfficientNetB0.
- Supervised control: one seed, 10 epochs, not converged on two splits, pcoder1 not trained.
- Wording: "Predify-style dynamics"; no claim about action selection or the brain.

# Report: degradation module and validation calibration (2026-11-30)

Plan: K1-K9 approved with defaults, plus the clarifications of 2026-11-29 (content mask, patches cut to
the content, > 1 pp rise rule, equality criterion "t = 0 identical, t >= 1 rel. diff <= 1e-6"), plus the
user's two additions (mIoU logged at every grid point; blur grid 0-16 px).
Nothing was run on the test split. Severities approved 2026-11-30 and frozen in `configs/degradations.json`.

**Status (2026-11-30): done.** Equality criterion revised and passed (section 5); UMD noise s1-s2 from a
fine grid (section 4b); all severities approved and written to `configs/degradations.json` and CLAUDE.md;
three s4 smoke runs passed (section 5b).
The PC steps are not bit-reproducible on the GPU (autograd backward on CUDA), so results at t >= 1 can
differ by ~1e-4 relative between two runs of the same code; the equality criterion allows for this.

## 0. Decisions written to CLAUDE.md
New section "Degradation decisions (approved 2026-11-29, before any degraded result)": where the
degradations act (`content`), the three kinds, occluded pixels in the metrics, calibration rule and grids,
the 1 pp rise rule, the 2 pp recovery-ratio margin, out-of-scope items. **No calibrated values.**

## 1. `content` mask + degradation functions
Files: `src/datasets.py` (new `content_mask(box, size)`; samples get `"content"`), `src/degrade.py`
(extended; the Gate 1 functions are unchanged), `tests/test_degrade.py`, `tests/test_datasets.py`.
- `content` = every non-padding pixel (from the same `fit_geometry` as the image). `valid` also excludes
  ignore pixels, so it is not used for degrading. Checked: content == valid on every IIT-AFF val crop and
  every UMD category val crop (0 differing pixels, logged by the calibration) and on the 3 real test samples.
- `gaussian_noise`: Gate 1 eps (seed 0, per uid), only on content, no clamp, same eps for all sigmas.
- `gaussian_blur_masked`: separable Gaussian, kernel 2*ceil(3 sigma)+1, zero padding,
  blur(x*c) / blur(c), padding set back to 0.
- Occlusion: `occlusion_rank` draws 28 px patches centred on uniformly drawn content pixels (cut to the
  content) until all content is covered, seeded by uid (seed 1), and stores per pixel the index of the
  first covering patch. `occlusion_masks(rank, p)` takes the first n patches with coverage >= p, so all
  severities are nested by construction. `degrade(x, content, uids, kind, param)` is the single entry point.
- Tests (17 in test_degrade.py, all pass): noise leaves padding unchanged, is batch-independent, sigma 0 =
  identity; kernel lengths (sigma 16 -> 97) and sum 1; blur of a constant stays constant up to the crop
  edge and the image border (no grey rim), padding stays 0; impulse -> outer(k, k); occlusion only on
  content, coverage in [p, p + one patch area / content area], nested, p = 1 covers all, thin crop
  (10 rows < 28) works, fill 0, same mask in another batch; occluded + visible counts = all counts.

## 2. Calibration helpers
`src/calibration.py` (pure numpy), `tests/test_calibration.py` (7 tests, all pass): grids, targets
clean*(1-d), linear interpolation with first crossing (hand-made linear curve -> exact values, first of
two crossings chosen), unreachable target raises, rise rule (+0.5 pp reported, +1.5 pp stop).

## 3. Figures
`scripts/plot_degradations.py` (PIL, CPU, 6 seeded val crops, rows = crops, columns = clean + s1..s4).
- Preview values: `results/degrade_examples_iit_aff_20261130-000257/`, `results/degrade_examples_umd_category_20261130-000304/`.
- Proposed values: `results/degrade_examples_iit_aff_20261130-004630/`, `results/degrade_examples_umd_category_20261130-010410/`.
I looked at the IIT-AFF ones: noise and blur only inside the crop, no grey rim at the crop edge under
blur, occlusion patches only inside the crop and nested, captions show actual coverage close to p.

## 4. Calibration (val, t = 0, plain VGG16 + the 3 seeds' heads)
`scripts/calibrate_degradations.py`: data loaded once, all 91 grid points evaluated per batch on the GPU.
1.36 GB GPU, 9.3 ms per crop and grid point. No NaN. **No hard stop in either dataset.**
Consistency check: at the clean point, every seed's top-1 equals the training-time val top-1 and the
same crops are correct (IIT: 87.63 / 87.27 / 87.34 %; UMD: 56.82 / 58.45 / 58.18 %).

| run | crops | time | clean top-1 | targets (s1..s4) |
|---|---|---|---|---|
| `results/degrade_calibration_iit_aff_20261130-000620` | 2,805 | 39.7 min | 87.42 % | 78.67, 65.56, 52.45, 34.97 % |
| `results/degrade_calibration_umd_category_20261130-004621` | 1,100 | 15.6 min | 57.82 % | 52.04, 43.36, 34.69, 23.13 % |

**PROPOSED severities (not approved, not in configs/):**

| kind | IIT-AFF s1..s4 | UMD (category, also for novel) s1..s4 |
|---|---|---|
| gaussian_noise (sigma, normalized units) | 0.29, 0.55, 0.79, 1.21 | **0.02**, 0.08, 0.14, 0.27 |
| gaussian_blur (sigma, px at 224) | 1.97, 3.03, 4.08, 5.57 | 1.37, 1.82, 2.41, **8.88** |
| occlusion (covered share of content) | 0.05, 0.10, 0.15, 0.25 | 0.07, 0.11, 0.15, 0.21 |

Rises <= 1 pp (reported, not stops): IIT blur +0.21 pp at 0.5 px; IIT occlusion +0.01 pp at 0.9;
UMD noise 9 rises of <= 0.03 pp on the floor (sigma >= 1.35); UMD blur +0.33 pp at 0.5 px, +0.21 / +0.18 pp
at 12 / 12.5 px; UMD occlusion +0.15 / +0.21 pp at 0.85 / 0.9.
Actual occlusion coverage on IIT val: mean p + ~0.01, max p + ~0.08 (small crops; one patch is a large share).

Curves (seed mean, %; full tables in `curves.json`, also per group imagenet / lab):

| IIT-AFF | top-1 | mIoU |
|---|---|---|
| clean | 87.4 | 52.3 |
| noise 0.30 / 0.55 / 0.80 / 1.20 | 78.3 / 65.5 / 51.8 / 35.2 | 36.7 / 24.5 / 14.8 / 6.0 |
| blur 2.0 / 3.0 / 4.0 / 5.5 | 78.4 / 66.0 / 53.6 / 35.6 | 40.2 / 31.3 / 22.8 / 13.4 |
| occlusion 0.05 / 0.10 / 0.15 / 0.25 | 78.4 / 66.1 / 53.1 / 34.2 | 43.6 / 37.5 / 31.7 / 22.1 |

### Things to look at before approving (observations; nothing was changed because of them)
1. **UMD noise s1 = 0.02 comes from the coarse grid.** UMD top-1 falls from 57.8 to 45.4 % already at
   sigma 0.05 (the first grid point), so s1 is a linear interpolation inside one grid step where the curve
   is probably not linear. Same, milder, for IIT occlusion s1 (0.05 is the first grid point, but that curve
   looks close to linear). A finer diagnostic grid (`--kinds gaussian_noise --grid 0 0.3 0.01`, ~5 min on
   UMD) would show it; I did not run it (not in the plan, and I stopped at the hard stop).
2. **UMD blur s4 = 8.88 lies on a plateau.** Top-1 drops to ~26.5 % at 3.5-4 px and then stays between
   26.5 and 24.8 % up to 8 px; the 23.1 % target is crossed only at 8.88 px. A plateau means small accuracy
   noise moves s4 by px, and s3 -> s4 jumps from 2.41 to 8.88 px. Valid under the rule, but your call.
3. **UMD has very sensitive and floored curves.** Noise: -21 % relative top-1 at sigma 0.05, floor 7.9 %
   from sigma ~0.9 on (all three seeds identical: probably one predicted class). Val is 12 tools / 12 of
   17 categories, so these curves rest on few objects.
4. **mIoU falls faster than top-1 under noise** (IIT: at noise s1 top-1 -10 % relative, mIoU ~-29 %
   relative), but not under occlusion (top-1 -10 %, mIoU ~-17 %). Descriptive only.
5. **Lab frames suffer more from occlusion than ImageNet photos** (IIT p = 0.10: lab 54.1 %, ImageNet
   76.4 % top-1); blur hurts them about equally.

## 4b. UMD noise fine grid (2026-11-30, your decision)
`results/degrade_calibration_umd_category_fine_noise_20261130-062806` (`--kinds gaussian_noise --grid 0 0.10
0.005 --tag fine_noise`, same 1,100 val crops, t = 0, same rule; 3.7 min). Clean check identical to training
val for all seeds; the shared grid points match the coarse run (0.05: 45.42 %, 0.10: 41.73 %). No rises at all.
Its `proposed.json` says "STOP: target 0.3469 not reached": expected, the fine grid ends at 0.10, so s3-s4
are outside it and stay from the 0.05 grid (as decided).

| sigma | 0 | 0.01 | 0.02 | 0.03 | 0.035 | 0.04 | 0.045 | 0.05 | 0.06 | 0.07 | 0.08 | 0.085 | 0.09 | 0.10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| top-1 % | 57.82 | 57.18 | 56.15 | 54.64 | 52.55 | 50.15 | 47.55 | 45.42 | 44.06 | 43.67 | 43.45 | 43.21 | 42.64 | 41.73 |
| mIoU % | 46.57 | 46.62 | 46.21 | 45.27 | 44.66 | 44.07 | 43.56 | 43.10 | 42.34 | 41.56 | 40.77 | 40.38 | 40.00 | 39.24 |

- **s1: target 52.04 % -> sigma 0.0361 -> 0.04** (coarse grid gave 0.02: the curve is flat up to ~0.03 and
  then drops steeply, so linear interpolation over 0..0.05 put s1 too low).
- **s2: target 43.36 % -> sigma 0.0819 -> 0.08** (unchanged). Note: s2 lies on a shallow stretch (top-1
  44.4 -> 43.2 % between 0.055 and 0.085), so small accuracy changes move s2 by a few hundredths.
- UMD noise final proposal: **0.04, 0.08, 0.14, 0.27**.

UMD blur s4 = 8.88 px: accepted by you under the rule. It lies on a plateau (top-1 ~26.5 -> 24.8 % from
3.5 to 8 px), so s3 -> s4 jumps from 2.41 to 8.88 px and s4 is sensitive to small accuracy changes.

## 5. Eval integration and equality test (hard stop resolved)
Files: `src/evaluate.py` (`run_condition(..., degrade_fn=None)`; with an occlusion mask it also stores
`counts_occluded`, `counts_visible`, `occluded_share`), `scripts/evaluate_decoder.py` (`--degradation`,
`--severity`, `--degradation-config`; any config other than `configs/degradations.json` marks the run
provisional and is refused on test; folder `..._<kind>_s<k>_main_...`; drift and t0_consistency only on clean),
`scripts/compare_eval_counts.py` (new, applies the approved criterion).

Equality test: `--degradation none --n-crops 128 --batch-size 16 --no-fbw` ->
`results/eval_iit_aff_val_clean_main_equality_20261130-010227`, compared with
`results/eval_iit_aff_val_clean_main_speed_bs16_20261129-210058`:

| check | result |
|---|---|
| t = 0 counts identical | **yes** |
| t >= 1 rel. count diff <= 1e-6 | **no**: 1.4e-5 (t = 1) rising to 1.4e-4 (t = 10); max 4 pixels per crop and class |
| category argmax identical | **no**: 1 flip (seed 1, t = 4) out of 128 x 3 x 11 |
| mIoU difference | <= 0.0022 pp at any t, any seed |

**Diagnosis (no GPU, from saved runs):** the same comparison between two runs of the *unchanged HEAD
code* (`..._speed_bs16_20261129-210058` vs the first 128 crops of `..._20261129-171033`, same crops,
batch 16) gives the same pattern: t = 0 identical, t >= 1 rel. diff 1.5e-5 .. 1.4e-4, argmax not identical.
So the difference is run-to-run GPU nondeterminism of the PC steps (they use autograd backward on CUDA),
already present before my change, not a bug in the integration. With `degrade_fn=None` the code path is
the old one. The 1e-6 criterion (which I suggested, taken from the t0_consistency check) is simply tighter
than this GPU's own repeatability.

Following the rule, I stopped: no provisional smoke runs at the proposed s4 values, no diagnostic runs.

**Update 2026-11-30: revised criterion (your decision, also in CLAUDE.md):** t = 0 counts and category
argmax identical; t >= 1 relative count difference <= 1e-3 per seed and t, |mIoU difference| <= 0.01 pp
per seed and t, category argmax mismatch <= 0.1 % of all (seed, t >= 1, crop) entries (I read the 0.1 %
as pooled over seeds, t >= 1 and crops; per (seed, t) it would need 0 flips out of 128 crops). No
deterministic mode. `scripts/compare_eval_counts.py` applies it; result saved as
`results/eval_iit_aff_val_clean_main_equality_20261130-010227/equality_check.json`:

| check | result |
|---|---|
| t = 0 counts and argmax identical | yes |
| t >= 1 rel. count diff <= 1e-3 | yes (max 1.4e-4) |
| t >= 1 abs. mIoU diff <= 0.01 pp | yes (max 0.0022 pp) |
| t >= 1 argmax mismatch <= 0.1 % | yes (1 of 3,840 = 0.026 %) |
| **pass** | **yes** (HEAD vs HEAD also passes: 1 of 3,840) |

## 5b. Smoke runs at s4 (approved config, IIT-AFF val, first 128 crops, t = 0..10)
Runs `results/eval_iit_aff_val_<kind>_s4_main_smoke_20261130-06xxxx` (noise 063554, blur 063718, occlusion
063839); not provisional (frozen config). 0.57-0.59 s per image, GPU max 3.66 GB allocated. Counts and
logits finite (weighted F-beta has NaN for classes absent from a crop, by design; equal NaN count in all
three runs).

Seed mean, %. Clean reference on the same 128 crops (`..._equality_20261130-010227`): mIoU 35.73 -> 35.54,
top-1 95.31 -> 94.53 (t = 0 -> 10).

| kind (s4) | param | mIoU t = 0 -> 10 | top-1 t = 0 -> 10 |
|---|---|---|---|
| gaussian_noise | 1.21 | 2.35 -> 2.49 | 16.67 -> 28.91 |
| gaussian_blur | 5.57 px | 4.35 -> 4.22 | 3.91 -> 5.21 |
| occlusion | 0.25 | 13.09 -> 13.25 | 36.46 -> 36.46 |

Checks: occlusion counts_occluded + counts_visible == counts (yes); actual coverage mean 0.259 (min 0.25,
max 0.28); occlusion t = 0 top-1 per seed equals the calibration's plain-VGG16 top-1 on the same crops at
p = 0.25 (35.94 / 35.94 / 37.50 %), so the eval path and the calibration apply the same degradation.
These 128 crops are the first ones of the val split (clean top-1 95 %, not the full-val 87 %), so the
numbers only show that the pipeline runs; they are not a result and must not be read as PC gains.

## 6. Decisions I took on my own
- `content_mask` as a separate helper instead of changing `crop_resize_pad`'s return value (no caller changes).
- Occlusion patch sequence runs until 100 % of the content is covered (independent of the grid, so
  calibration and evaluation use the same masks); cost ~ms per crop on CPU.
- Calibration stores per-crop correctness and group-summed counts (not per-crop counts: 90 MB); mIoU per
  group is in `curves.json`.
- Curves figure drawn with PIL (matplotlib is not installed in the pcaff env; I did not install anything).
- `--grid LO HI STEP` added to the calibration script for diagnostic runs only (output marked
  "DIAGNOSTIC ... not a proposal"); not used.
- Blur on CUDA runs through cuDNN convolutions, which on the RTX 3060 may use TF32 (PyTorch default for
  convolutions, as for the VGG16 layers). Relative error ~1e-3 of pixel values; calibration and evaluation
  use the same path. Not changed.
- Smoke folder `results/degrade_calibration_iit_aff_smoke_20261130-000442` (64 crops) left in place.
- `scripts/plot_degradations.py --params` also reads `configs/degradations.json`; figures with the final
  values: `results/degrade_examples_iit_aff_20261130-063623/`, `results/degrade_examples_umd_category_20261130-063631/`
  (the earlier UMD "proposed" figure shows the old noise s1 = 0.02).
- Equality: the 0.1 % argmax limit is read as pooled over (seed, t >= 1, crop).

## 7. Open items
- Done: `notebooks/04_degradations.ipynb` (val, t = 0, descriptive) with `scripts/analyze_degradations.py`
  -> `results/degrade_effects_iit_aff_20261130-073924/`, `results/degrade_effects_umd_category_20261130-074550/`.
- The full test suite (GPU tests) was not re-run; the CPU subset passes.

## How to check by hand (Windows, repo root, `PY = /c/Users/aebul/anaconda3/envs/pcaff/python.exe`)
1. Unit tests: `PY -m pytest tests/test_degrade.py tests/test_calibration.py tests/test_datasets.py -v`
   -> all pass (17 + 7 + datasets). The related CPU set (degrade, calibration, datasets, metrics,
   baselines, decoder, overlays) gave 93 passed. The full suite (GPU tests) was not run.
2. Figures: open `results/degrade_examples_iit_aff_20261130-004630/*.png` -> grey padding untouched,
   blur without grey rim, occlusion patches only inside the crop and growing (s1 patches still in s4).
3. Calibration: `results/degrade_calibration_iit_aff_20261130-000620/proposed.json` -> severities as in
   section 4, every `kind_status` "ok ..."; `config.json` -> `content_valid_mismatch_pixels` 0,
   `clean_check` `same_correct_crops` true for all seeds; `curves.png` -> decreasing curves, ticks at the
   proposed values. Same for `results/degrade_calibration_umd_category_20261130-004621/`.
4. Hard stop: `PY scripts/compare_eval_counts.py --run results/eval_iit_aff_val_clean_main_equality_20261130-010227 --ref results/eval_iit_aff_val_clean_main_speed_bs16_20261129-210058`
   -> `t0_identical: true`, `pass: true` with the revised criterion (was `false` with 1e-6). HEAD vs HEAD:
   `PY scripts/compare_eval_counts.py --run results/eval_iit_aff_val_clean_main_speed_bs16_20261129-210058 --ref results/eval_iit_aff_val_clean_main_20261129-171033`
   -> the same pattern (rel. diff up to ~1.4e-4 at t >= 1), also `pass: true`.
5. Re-run the calibration yourself (UMD, ~16 min):
   `PY scripts/calibrate_degradations.py --train-run results/train_decoder_umd_category_20261129-220301 --device cuda`
   -> same `proposed.json` values.

## Files
Changed: `CLAUDE.md`, `src/datasets.py`, `src/degrade.py`, `src/evaluate.py`, `scripts/evaluate_decoder.py`,
`tests/test_datasets.py`, `tests/test_degrade.py`.
New: `src/calibration.py`, `scripts/calibrate_degradations.py`, `scripts/plot_degradations.py`,
`scripts/compare_eval_counts.py`, `tests/test_calibration.py`, `REPORT_degrade.md`, `configs/degradations.json`.
Notebook: `notebooks/04_degradations.ipynb`, numbers from `scripts/analyze_degradations.py`.

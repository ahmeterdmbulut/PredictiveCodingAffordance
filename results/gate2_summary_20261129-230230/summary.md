# Gate 2 summary (2026-11-29)

Evaluation `results/eval_umd_val_clean_main_20261129-224916`, training `results/train_decoder_umd_category_20261129-220301`, oracle `results/objmask_umd_category_val_20261129-220033`.
UMD category split val, clean, fixed + PCoderN, seeds [0, 1, 2], 1100 crops, threshold 0.5, t = 0..10.

Gate 2 numbers reported only (Plan B1 is decided on IIT-AFF val): (a) and (b) do not hold.

| rule | pass | detail |
|---|---|---|
| (a) mean mIoU(0) > oracle mIoU and grouped bootstrap CI lower bound of (decoder - oracle) > 0 | FAIL | `{"mean_miou_t0": 46.57, "oracle_miou": 56.54, "diff": -9.91, "ci95_low": -11.59, "ci95_high": -8.19}` |
| (b) std over seeds (ddof 1) of mIoU(0) and top-1(0) <= 1.0 pp | PASS | `{"std_miou_t0": 0.136, "std_top1_t0": 0.877, "max": 1.0}` |
| (c) clean \|mIoU(T) - mIoU(0)\| <= 2.0 pp (mean), <= 3.0 pp (each seed); \|top-1 change\| <= 2.0 pp [not deciding] | PASS | `{"miou_mean_change": -0.07, "miou_seed_changes": [0.03, -0.08, -0.15], "top1_mean_change": -0.0, "T": 10}` |

t = 0 consistency (PVGG16 t = 0 vs plain VGG16 at training): PASS (`{"0": {"counts_equal": true, "max_abs_count_diff": 0, "total_abs_count_diff": 0, "total_count": 11243312, "rel_diff": 0.0, "miou_abs_diff": 0.0, "cat_logits_max_abs_diff": 0.0, "cat_argmax_equal": true}, "1": {"counts_equal": true, "max_abs_count_diff": 0, "total_abs_count_diff": 0, "total_count": 11212040, "rel_diff": 0.0, "miou_abs_diff": 0.0, "cat_logits_max_abs_diff": 0.0, "cat_argmax_equal": true}, "2": {"counts_equal": true, "max_abs_count_diff": 0, "total_abs_count_diff": 0, "total_count": 11012268, "rel_diff": 0.0, "miou_abs_diff": 0.0, "cat_logits_max_abs_diff": 0.0, "cat_argmax_equal": true}}`)

## mIoU (%) at t = 0

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| decoder | 46.46 | 46.72 | 46.53 | 46.57 |
| decoder restricted to oracle silhouette (diagnostic) | 48.69 | 48.83 | 48.57 | 48.70 |
| object-mask oracle | | | | 56.54 |

Bootstrap (seed-mean decoder - oracle), 1100 frames resampled: -9.91 pp, 95 % CI [-11.59, -8.19].

## Per-class IoU (%) at t = 0

| affordance | decoder mean | seed std | restricted to silhouette | oracle | decoder F1 mean |
|---|---|---|---|---|---|
| grasp | 57.63 | 0.46 | 65.93 | 38.18 | 73.12 |
| cut | 52.04 | 2.73 | 54.02 | 54.42 | 68.43 |
| scoop | 18.82 | 2.07 | 19.38 | 58.19 | 31.64 |
| contain | 83.75 | 0.86 | 85.06 | 64.35 | 91.15 |
| pound | 25.09 | 5.12 | 25.67 | 53.07 | 39.93 |
| support | 20.33 | 2.26 | 20.93 | 80.46 | 33.76 |
| wrap-grasp | 68.33 | 1.09 | 69.89 | 47.10 | 81.18 |

## Clean curves over t (seed mean, %)

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mIoU | 46.57 | 46.62 | 46.54 | 46.51 | 46.50 | 46.50 | 46.50 | 46.50 | 46.50 | 46.50 | 46.50 |
| mIoU silhouette | 48.70 | 48.80 | 48.73 | 48.70 | 48.69 | 48.69 | 48.69 | 48.69 | 48.69 | 48.69 | 48.69 |
| top-1 | 57.82 | 57.64 | 57.76 | 57.82 | 57.79 | 57.79 | 57.82 | 57.82 | 57.82 | 57.82 | 57.82 |

## Groups (seed mean, %)

| group | crops | mIoU t=0 | mIoU t=10 | oracle | top-1 t=0 | top-1 t=10 |
|---|---|---|---|---|---|---|
| umd | 1100 | 46.57 | 46.50 | 56.54 | 57.82 | 57.82 |

## Clean feature drift (mean over 110 crops)

| PCoder | t=0 | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pc1 | 0.000 | 0.036 | 0.041 | 0.042 | 0.042 | 0.042 | 0.042 | 0.042 | 0.042 | 0.042 | 0.042 |
| pc2 | 0.000 | 0.059 | 0.072 | 0.076 | 0.077 | 0.077 | 0.077 | 0.077 | 0.077 | 0.077 | 0.077 |
| pc3 | 0.000 | 0.088 | 0.110 | 0.116 | 0.118 | 0.119 | 0.119 | 0.119 | 0.119 | 0.119 | 0.119 |
| pc4 | 0.000 | 0.122 | 0.152 | 0.160 | 0.163 | 0.164 | 0.164 | 0.164 | 0.164 | 0.164 | 0.164 |
| pc5 | 0.000 | 0.080 | 0.116 | 0.131 | 0.136 | 0.137 | 0.138 | 0.138 | 0.138 | 0.138 | 0.138 |

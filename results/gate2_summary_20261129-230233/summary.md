# Gate 2 summary (2026-11-29)

Evaluation `results/eval_umd_val_clean_main_20261129-225707`, training `results/train_decoder_umd_novel_20261129-222447`, oracle `results/objmask_umd_novel_val_20261129-220107`.
UMD novel split val, clean, fixed + PCoderN, seeds [0, 1, 2], 726 crops, threshold 0.5, t = 0..10.

Gate 2 numbers reported only (Plan B1 is decided on IIT-AFF val): (a) and (b) do not hold. No category read-out: top-1 parts n/a.

| rule | pass | detail |
|---|---|---|
| (a) mean mIoU(0) > oracle mIoU and grouped bootstrap CI lower bound of (decoder - oracle) > 0 | FAIL | `{"mean_miou_t0": 54.58, "oracle_miou": 53.7, "diff": 0.9, "ci95_low": -1.08, "ci95_high": 2.85}` |
| (b) std over seeds (ddof 1) of mIoU(0) and top-1(0) <= 1.0 pp | FAIL | `{"std_miou_t0": 1.307, "std_top1_t0": "n/a", "max": 1.0}` |
| (c) clean \|mIoU(T) - mIoU(0)\| <= 2.0 pp (mean), <= 3.0 pp (each seed); \|top-1 change\| <= 2.0 pp [not deciding] | PASS | `{"miou_mean_change": -0.01, "miou_seed_changes": [0.08, -0.11, -0.0], "top1_mean_change": "n/a", "T": 10}` |

t = 0 consistency (PVGG16 t = 0 vs plain VGG16 at training): PASS (`{"0": {"counts_equal": true, "max_abs_count_diff": 0, "total_abs_count_diff": 0, "total_count": 8056887, "rel_diff": 0.0, "miou_abs_diff": 0.0}, "1": {"counts_equal": true, "max_abs_count_diff": 0, "total_abs_count_diff": 0, "total_count": 8157815, "rel_diff": 0.0, "miou_abs_diff": 0.0}, "2": {"counts_equal": true, "max_abs_count_diff": 0, "total_abs_count_diff": 0, "total_count": 8136984, "rel_diff": 0.0, "miou_abs_diff": 0.0}}`)

## mIoU (%) at t = 0

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| decoder | 53.26 | 55.88 | 54.61 | 54.58 |
| decoder restricted to oracle silhouette (diagnostic) | 56.05 | 58.78 | 57.57 | 57.47 |
| object-mask oracle | | | | 53.70 |

Bootstrap (seed-mean decoder - oracle), 726 frames resampled: 0.90 pp, 95 % CI [-1.08, 2.85].

## Per-class IoU (%) at t = 0

| affordance | decoder mean | seed std | restricted to silhouette | oracle | decoder F1 mean |
|---|---|---|---|---|---|
| grasp | 62.50 | 0.28 | 73.16 | 36.46 | 76.92 |
| cut | 54.45 | 0.74 | 56.14 | 38.79 | 70.51 |
| scoop | 31.15 | 0.78 | 31.71 | 60.76 | 47.50 |
| contain | 86.50 | 0.84 | 89.81 | 73.82 | 92.76 |
| pound | 41.21 | 5.87 | 42.04 | 55.43 | 58.21 |
| support | 35.12 | 3.63 | 35.32 | 64.22 | 51.91 |
| wrap-grasp | 71.15 | 0.67 | 74.10 | 46.39 | 83.14 |

## Clean curves over t (seed mean, %)

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mIoU | 54.58 | 54.76 | 54.67 | 54.61 | 54.58 | 54.58 | 54.57 | 54.57 | 54.57 | 54.57 | 54.57 |
| mIoU silhouette | 57.47 | 57.71 | 57.60 | 57.54 | 57.51 | 57.51 | 57.50 | 57.50 | 57.50 | 57.50 | 57.50 |

## Groups (seed mean, %)

| group | crops | mIoU t=0 | mIoU t=10 | oracle | top-1 t=0 | top-1 t=10 |
|---|---|---|---|---|---|---|
| umd | 726 | 54.58 | 54.57 | 53.70 | n/a | n/a |

## Clean feature drift (mean over 73 crops)

| PCoder | t=0 | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pc1 | 0.000 | 0.035 | 0.040 | 0.041 | 0.041 | 0.041 | 0.041 | 0.041 | 0.041 | 0.041 | 0.041 |
| pc2 | 0.000 | 0.059 | 0.072 | 0.076 | 0.077 | 0.077 | 0.077 | 0.077 | 0.077 | 0.077 | 0.077 |
| pc3 | 0.000 | 0.089 | 0.111 | 0.117 | 0.119 | 0.120 | 0.120 | 0.120 | 0.120 | 0.120 | 0.120 |
| pc4 | 0.000 | 0.122 | 0.152 | 0.161 | 0.164 | 0.165 | 0.165 | 0.165 | 0.165 | 0.165 | 0.165 |
| pc5 | 0.000 | 0.081 | 0.119 | 0.134 | 0.139 | 0.141 | 0.141 | 0.141 | 0.142 | 0.142 | 0.142 |

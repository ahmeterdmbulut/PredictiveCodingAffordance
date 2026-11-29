# Gate 2 summary (2026-11-29)

Evaluation `results/eval_iit_aff_val_clean_main_20261129-171033`, training `results/train_decoder_iit_aff_20261129-154404`, oracle `results/objmask_iit_aff_val_20261129-153808`.
IIT-AFF val, clean, fixed + PCoderN, seeds [0, 1, 2], 2805 crops, threshold 0.5, t = 0..10.

**Gate 2: PASS** (decided by (a) and (b); (c) is reported only).

| rule | pass | detail |
|---|---|---|
| (a) mean mIoU(0) > oracle mIoU and grouped bootstrap CI lower bound of (decoder - oracle) > 0 | PASS | `{"mean_miou_t0": 52.25, "oracle_miou": 47.31, "diff": 4.94, "ci95_low": 3.52, "ci95_high": 6.27}` |
| (b) std over seeds (ddof 1) of mIoU(0) and top-1(0) <= 1.0 pp | PASS | `{"std_miou_t0": 0.223, "std_top1_t0": 0.189, "max": 1.0}` |
| (c) clean \|mIoU(T) - mIoU(0)\| <= 2.0 pp (mean), <= 3.0 pp (each seed); \|top-1 change\| <= 2.0 pp [not deciding] | PASS | `{"miou_mean_change": 0.22, "miou_seed_changes": [0.19, 0.21, 0.27], "top1_mean_change": 0.02, "T": 10}` |

t = 0 consistency (PVGG16 t = 0 vs plain VGG16 at training): PASS (`{"0": {"counts_equal": false, "max_abs_count_diff": 1, "total_abs_count_diff": 1, "total_count": 41575326, "rel_diff": 2.4052727812645414e-08, "miou_abs_diff": 9.495939590209446e-09, "cat_logits_max_abs_diff": 0.0, "cat_argmax_equal": true}, "1": {"counts_equal": false, "max_abs_count_diff": 1, "total_abs_count_diff": 1, "total_count": 41808310, "rel_diff": 2.3918689848979784e-08, "miou_abs_diff": 6.562445586943966e-09, "cat_logits_max_abs_diff": 0.0, "cat_argmax_equal": true}, "2": {"counts_equal": false, "max_abs_count_diff": 1, "total_abs_count_diff": 3, "total_count": 41422532, "rel_diff": 7.242435107540022e-08, "miou_abs_diff": 2.9875832918691003e-09, "cat_logits_max_abs_diff": 0.0, "cat_argmax_equal": true}}`)

## mIoU (%) at t = 0

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| decoder | 52.22 | 52.04 | 52.48 | 52.25 |
| decoder restricted to oracle silhouette (diagnostic) | 57.07 | 57.00 | 57.26 | 57.11 |
| object-mask oracle | | | | 47.31 |

Bootstrap (seed-mean decoder - oracle), 1748 images resampled: 4.94 pp, 95 % CI [3.52, 6.27].

## Per-class IoU (%) at t = 0

| affordance | decoder mean | seed std | restricted to silhouette | oracle | decoder F1 mean |
|---|---|---|---|---|---|
| contain | 67.89 | 0.63 | 73.53 | 52.03 | 80.88 |
| cut | 30.05 | 0.81 | 32.33 | 21.54 | 46.21 |
| display | 70.03 | 0.22 | 78.52 | 96.62 | 82.37 |
| engine | 56.58 | 0.72 | 61.45 | 60.15 | 72.27 |
| grasp | 50.57 | 0.33 | 57.84 | 35.82 | 67.17 |
| hit | 76.54 | 1.00 | 79.73 | 53.77 | 86.71 |
| pound | 28.52 | 1.38 | 31.74 | 15.54 | 44.37 |
| support | 30.65 | 0.88 | 32.57 | 25.52 | 46.91 |
| w-grasp | 59.38 | 0.10 | 66.27 | 64.76 | 74.52 |

## Clean curves over t (seed mean, %)

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mIoU | 52.25 | 52.52 | 52.51 | 52.49 | 52.47 | 52.47 | 52.47 | 52.47 | 52.47 | 52.47 | 52.47 |
| mIoU silhouette | 57.11 | 57.43 | 57.40 | 57.36 | 57.34 | 57.34 | 57.33 | 57.33 | 57.33 | 57.33 | 57.33 |
| top-1 | 87.42 | 87.42 | 87.44 | 87.46 | 87.45 | 87.45 | 87.44 | 87.44 | 87.44 | 87.44 | 87.44 |

## Groups (seed mean, %)

| group | crops | mIoU t=0 | mIoU t=10 | oracle | top-1 t=0 | top-1 t=10 |
|---|---|---|---|---|---|---|
| imagenet | 1510 | 47.45 | 48.00 | 66.31 | 90.24 | 90.29 |
| lab | 1295 | 54.12 | 54.10 | 37.13 | 84.12 | 84.12 |

## Clean feature drift (mean over 281 crops)

| PCoder | t=0 | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pc1 | 0.000 | 0.032 | 0.036 | 0.037 | 0.037 | 0.037 | 0.037 | 0.037 | 0.037 | 0.037 | 0.037 |
| pc2 | 0.000 | 0.060 | 0.072 | 0.075 | 0.076 | 0.076 | 0.076 | 0.076 | 0.076 | 0.076 | 0.076 |
| pc3 | 0.000 | 0.090 | 0.111 | 0.117 | 0.118 | 0.119 | 0.119 | 0.119 | 0.119 | 0.119 | 0.119 |
| pc4 | 0.000 | 0.126 | 0.156 | 0.165 | 0.167 | 0.168 | 0.169 | 0.169 | 0.169 | 0.169 | 0.169 |
| pc5 | 0.000 | 0.086 | 0.126 | 0.142 | 0.148 | 0.150 | 0.150 | 0.150 | 0.151 | 0.151 | 0.151 |

# Gate 2 val numbers by group (2026-11-29)

From `results/eval_iit_aff_val_clean_main_20261129-171033/counts.npz`, t = 0, clean val. Descriptive only (Gate 2 is decided on the whole val split). Numbers in %.

## A. Affordance x group: IoU decoder / restricted to silhouette / oracle

| affordance | group | crops with it | median part share of silhouette | decoder | restricted | oracle |
|---|---|---|---|---|---|---|
| contain | imagenet | 508 | 61.5 | 67.5 | 75.3 | 55.0 |
| contain | lab | 715 | 45.8 | 68.4 | 71.4 | 48.9 |
| cut | imagenet | 74 | 58.1 | 26.4 | 30.1 | 57.5 |
| cut | lab | 312 | 12.6 | 32.0 | 33.4 | 16.4 |
| display | imagenet | 365 | 100.0 | 70.4 | 78.7 | 100.0 |
| display | lab | 34 | 56.3 | 64.9 | 75.8 | 60.9 |
| engine | imagenet | 90 | 71.6 | 42.2 | 46.6 | 70.7 |
| engine | lab | 119 | 71.1 | 67.4 | 72.4 | 54.4 |
| grasp | imagenet | 685 | 37.1 | 39.6 | 47.6 | 41.4 |
| grasp | lab | 1197 | 30.0 | 57.9 | 64.1 | 33.2 |
| hit | imagenet | 89 | 78.8 | 62.4 | 67.5 | 78.9 |
| hit | lab | 414 | 54.1 | 80.4 | 82.9 | 49.8 |
| pound | imagenet | 104 | 37.2 | 26.6 | 29.9 | 47.5 |
| pound | lab | 352 | 9.0 | 30.6 | 33.6 | 9.4 |
| support | imagenet | 109 | 69.3 | 32.0 | 34.1 | 76.8 |
| support | lab | 381 | 13.6 | 29.2 | 31.0 | 14.8 |
| w-grasp | imagenet | 358 | 77.4 | 59.9 | 66.6 | 68.9 |
| w-grasp | lab | 95 | 56.1 | 56.3 | 63.9 | 46.5 |

## B. Single- vs multi-affordance crops: mIoU over the affordances present in the cell

| group / crops | crops | affordances | decoder | restricted | oracle |
|---|---|---|---|---|---|
| imagenet/single | 638 | 9 | 35.3 | 39.8 | 100.0 |
| imagenet/multi | 872 | 8 | 44.2 | 49.2 | 57.9 |
| lab/single | 29 | 1 | 89.1 | 94.1 | 100.0 |
| lab/multi | 1266 | 9 | 54.0 | 58.5 | 36.8 |

## C. Object category x group: mIoU over the affordances present in the cell

| group / category | crops | affordances present | decoder mIoU | oracle mIoU | category top-1 |
|---|---|---|---|---|---|
| imagenet/bowl | 220 | contain, grasp, w-grasp | 45.1 | 42.1 | 89.2 |
| imagenet/tvm | 365 | display | 74.4 | 100.0 | 98.4 |
| imagenet/pan | 109 | contain, grasp, support | 33.7 | 62.7 | 86.9 |
| imagenet/hammer | 104 | grasp, pound | 36.3 | 50.3 | 86.2 |
| imagenet/knife | 75 | cut, grasp | 30.1 | 50.7 | 84.4 |
| imagenet/cup | 215 | contain, grasp, w-grasp | 41.8 | 67.0 | 92.2 |
| imagenet/drill | 90 | engine, grasp | 31.9 | 50.4 | 88.1 |
| imagenet/racket | 90 | grasp, hit | 49.6 | 50.6 | 90.4 |
| imagenet/spatula | 111 | contain, grasp, support | 20.8 | 67.8 | 74.2 |
| imagenet/bottle | 131 | contain, grasp | 29.2 | 50.1 | 90.1 |
| lab/bowl | 124 | contain, cut, engine, grasp, hit, support | 30.7 | 21.8 | 100.0 |
| lab/tvm | 17 | contain, display, grasp, w-grasp | 48.8 | 25.0 | 100.0 |
| lab/pan | 100 | contain, cut, grasp, hit, pound, support, w-grasp | 40.8 | 19.9 | 62.0 |
| lab/hammer | 216 | contain, cut, engine, grasp, hit, pound, support, w-grasp | 24.5 | 25.5 | 61.0 |
| lab/knife | 166 | contain, cut, grasp, hit, pound, support | 35.8 | 28.8 | 85.7 |
| lab/cup | 67 | contain, grasp, pound, w-grasp | 36.1 | 25.9 | 100.0 |
| lab/drill | 98 | contain, engine, grasp, pound, support, w-grasp | 30.6 | 22.6 | 97.3 |
| lab/racket | 216 | contain, cut, grasp, hit, pound, support | 31.7 | 20.0 | 96.5 |
| lab/spatula | 178 | contain, cut, grasp, hit, pound, support, w-grasp | 29.9 | 20.6 | 75.1 |
| lab/bottle | 113 | contain, cut, display, grasp, pound | 36.3 | 23.5 | 95.6 |

# Gate 2 (a) difference under different bootstrap units (2026-11-29)

Diagnostic only; the Gate 2 rule (image units) is unchanged. Decoder - oracle mIoU, pp, IIT-AFF val, clean, t = 0, 10000 resamples, seed 0.

| row | unit | crops | units | diff | 95 % CI | width |
|---|---|---|---|---|---|---|
| gate2_rule | image | 2805 | 1748 | +4.94 | [+3.52, +6.27] | 2.75 |
| proposed | lab session / ImageNet image | 2805 | 1294 | +4.94 | [-1.23, +7.82] | 9.05 |
| proposed_stratified | lab session / ImageNet image, within group | 2805 | 1294 | +4.94 | [+0.75, +7.15] | 6.40 |
| imagenet_only | image | 1510 | 1274 | -18.86 | [-20.83, -16.88] | 3.95 |
| lab_only | session | 1295 | 20 | +16.97 | [+6.77, +21.11] | 14.34 |

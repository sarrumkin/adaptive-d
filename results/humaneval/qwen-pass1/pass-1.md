# HumanEval Python · Qwen3-1.7B Q8_0 · pass 1

This standalone estimate covers one pass of ORX `d45a82e3-f447-401e-9a0c-5b549046745f` at `5dcaf66962038a81c9c1de4016d60393e0d93f0a`. The primary analysis requires both passes. Intervals here are descriptive and use 50,000 resamples of 16 blocks with seed 20261228. A positive change favors Adaptive-DSpark.

## Excluding router training and calibration tasks · 134 tasks

| Method | Tokens/s | Adaptive-DSpark change | Paired 95% CI | At limit | AR differences, IDs / stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 156.34 | — | — | 53 | 0 / 0 |
| DFlash2 K4 | 154.48 | +1.20% | -2.51% … +4.13% | 53 | 0 / 0 |
| Python 8K | 152.50 | +2.51% | -2.06% … +6.68% | 53 | 0 / 0 |
| Route once | 150.13 | +4.13% | -0.24% … +8.55% | 53 | 0 / 0 |
| FR32 | 149.36 | +4.67% | +0.16% … +8.92% | 53 | 0 / 0 |
| DSpark K3 | 124.48 | +25.59% | +21.10% … +29.23% | 53 | 0 / 0 |
| n-gram (2, 4) | 115.57 | +35.28% | +28.57% … +41.69% | 53 | 0 / 0 |
| EAGLE-3 K1 | 88.59 | +76.47% | +70.46% … +81.48% | 53 | 0 / 0 |
| AR | 71.18 | +119.65% | +111.86% … +129.39% | 53 | 0 / 0 |

## Full HumanEval · 164 tasks

| Method | Tokens/s | Adaptive-DSpark change | Paired 95% CI | At limit | AR differences, IDs / stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 158.99 | — | — | 69 | 0 / 0 |
| DFlash2 K4 | 156.54 | +1.56% | -1.84% … +4.25% | 69 | 0 / 0 |
| Python 8K | 154.03 | +3.22% | -1.28% … +7.35% | 69 | 0 / 0 |
| Route once | 151.31 | +5.08% | +0.59% … +10.08% | 69 | 0 / 0 |
| FR32 | 150.60 | +5.57% | +1.41% … +9.26% | 69 | 0 / 0 |
| DSpark K3 | 125.30 | +26.89% | +22.53% … +30.38% | 69 | 0 / 0 |
| n-gram (2, 4) | 118.44 | +34.24% | +28.31% … +40.18% | 69 | 0 / 0 |
| EAGLE-3 K1 | 89.32 | +77.99% | +72.14% … +83.09% | 69 | 0 / 0 |
| AR | 71.22 | +123.23% | +114.70% … +134.41% | 69 | 0 / 0 |

## No overlap with documented prior panels · 68 tasks

| Method | Tokens/s | Adaptive-DSpark change | Paired 95% CI | At limit | AR differences, IDs / stop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 156.57 | — | — | 33 | 0 / 0 |
| DFlash2 K4 | 155.50 | +0.69% | -3.64% … +4.53% | 33 | 0 / 0 |
| Python 8K | 152.81 | +2.46% | -2.23% … +6.78% | 33 | 0 / 0 |
| Route once | 148.82 | +5.21% | +0.07% … +10.66% | 33 | 0 / 0 |
| FR32 | 147.99 | +5.80% | +2.10% … +9.24% | 33 | 0 / 0 |
| DSpark K3 | 124.93 | +25.33% | +20.31% … +29.63% | 33 | 0 / 0 |
| n-gram (2, 4) | 123.65 | +26.63% | +16.50% … +36.02% | 33 | 0 / 0 |
| EAGLE-3 K1 | 89.33 | +75.28% | +69.23% … +81.02% | 33 | 0 / 0 |
| AR | 71.16 | +120.04% | +111.42% … +129.67% | 33 | 0 / 0 |

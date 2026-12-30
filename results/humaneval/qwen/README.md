# HumanEval Python · Qwen3-1.7B Q8_0

**Adaptive-DSpark was faster.** On 134 held-out tasks, Adaptive-DSpark changed decode throughput by **+4.29%** relative to FR32 (paired 95% CI from +1.67% to +6.79%). All Adaptive-DSpark token sequences and stop reasons matched AR.

ORX `d45a82e3-f447-401e-9a0c-5b549046745f`, commit `5dcaf66962038a81c9c1de4016d60393e0d93f0a`, Apple M1 Pro, Metal. Two passes with a 128-token cap. Decode time starts after the first token. Response time includes prompt processing. We exclude loading and warm-up, retain all responses in throughput and do not execute generated code.

The held-out comparison above is primary. Other intervals are descriptive. Paired resampling keeps both passes of each of the 16 blocks together. Subsets overlap.

## Excluding router training and calibration tasks

Each method completed 134 tasks twice for 268 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 156.62 | 156.34 | 156.90 | 2.153 | 0.758 | 106 | 0 / 0 / 0 |
| DFlash2 K4 | 154.12 | 154.48 | 153.77 | 2.119 | 0.767 | 106 | 0 / 0 / 0 |
| Python 8K | 152.73 | 152.50 | 152.95 | 2.100 | 0.774 | 106 | 0 / 0 / 0 |
| Route once | 151.64 | 150.13 | 153.18 | 2.085 | 0.779 | 106 | 0 / 0 / 0 |
| FR32 | 150.17 | 149.36 | 150.99 | 2.065 | 0.785 | 106 | 0 / 0 / 0 |
| DSpark K3 | 125.02 | 124.48 | 125.57 | 1.719 | 0.912 | 106 | 0 / 0 / 0 |
| n-gram (2, 4) | 116.70 | 115.57 | 117.86 | 1.604 | 0.966 | 106 | 0 / 0 / 0 |
| EAGLE-3 K1 | 88.76 | 88.59 | 88.92 | 1.220 | 1.251 | 106 | 0 / 0 / 0 |
| AR | 72.74 | 71.18 | 74.37 | 1.000 | 1.466 | 106 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +115.32% | +111.09% … +120.67% | 16/16 |
| n-gram (2, 4) | +34.20% | +28.79% … +39.59% | 16/16 |
| DSpark K3 | +25.27% | +22.84% … +27.51% | 16/16 |
| DFlash2 K4 | +1.62% | -0.74% … +3.83% | 12/16 |
| EAGLE-3 K1 | +76.45% | +72.89% … +79.90% | 16/16 |
| FR32 | +4.29% | +1.67% … +6.79% | 12/16 |
| Python 8K | +2.55% | +0.09% … +4.87% | 12/16 |
| Route once | +3.28% | +0.69% … +5.66% | 12/16 |

Adaptive-DSpark switched vocabularies 3160 times in 266 of 268 responses. It chose Python in 4638 of 7318 rounds. The target accepted 18428 of 29072 proposed tokens.

## Full HumanEval

Each method completed 164 tasks twice for 328 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 159.05 | 158.99 | 159.11 | 2.183 | 0.753 | 138 | 0 / 0 / 0 |
| DFlash2 K4 | 156.23 | 156.54 | 155.91 | 2.144 | 0.762 | 138 | 0 / 0 / 0 |
| Python 8K | 154.25 | 154.03 | 154.47 | 2.117 | 0.772 | 138 | 0 / 0 / 0 |
| Route once | 153.15 | 151.31 | 155.03 | 2.102 | 0.777 | 138 | 0 / 0 / 0 |
| FR32 | 151.23 | 150.60 | 151.86 | 2.076 | 0.784 | 138 | 0 / 0 / 0 |
| DSpark K3 | 125.94 | 125.30 | 126.58 | 1.729 | 0.912 | 138 | 0 / 0 / 0 |
| n-gram (2, 4) | 119.59 | 118.44 | 120.76 | 1.642 | 0.952 | 138 | 0 / 0 / 0 |
| EAGLE-3 K1 | 89.40 | 89.32 | 89.48 | 1.227 | 1.250 | 138 | 0 / 0 / 0 |
| AR | 72.85 | 71.22 | 74.55 | 1.000 | 1.475 | 138 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +118.32% | +113.67% … +124.67% | 16/16 |
| n-gram (2, 4) | +33.00% | +27.69% … +38.70% | 16/16 |
| DSpark K3 | +26.29% | +24.00% … +28.40% | 16/16 |
| DFlash2 K4 | +1.81% | -0.41% … +3.86% | 12/16 |
| EAGLE-3 K1 | +77.90% | +74.57% … +81.20% | 16/16 |
| FR32 | +5.17% | +2.75% … +7.39% | 14/16 |
| Python 8K | +3.11% | +0.53% … +5.56% | 12/16 |
| Route once | +3.85% | +1.13% … +6.56% | 12/16 |

Adaptive-DSpark switched vocabularies 3900 times in 326 of 328 responses. It chose Python in 5634 of 8900 rounds. The target accepted 22904 of 35356 proposed tokens.

## No overlap with documented prior panels

Each method completed 68 tasks twice for 136 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 157.50 | 156.57 | 158.45 | 2.165 | 0.792 | 66 | 0 / 0 / 0 |
| DFlash2 K4 | 154.89 | 155.50 | 154.29 | 2.129 | 0.801 | 66 | 0 / 0 / 0 |
| Python 8K | 152.76 | 152.81 | 152.71 | 2.099 | 0.812 | 66 | 0 / 0 / 0 |
| Route once | 151.37 | 148.82 | 154.01 | 2.080 | 0.820 | 66 | 0 / 0 / 0 |
| FR32 | 149.62 | 147.99 | 151.28 | 2.056 | 0.826 | 66 | 0 / 0 / 0 |
| DSpark K3 | 125.70 | 124.93 | 126.47 | 1.727 | 0.954 | 66 | 0 / 0 / 0 |
| n-gram (2, 4) | 124.25 | 123.65 | 124.87 | 1.708 | 0.962 | 66 | 0 / 0 / 0 |
| EAGLE-3 K1 | 89.17 | 89.33 | 89.01 | 1.225 | 1.312 | 66 | 0 / 0 / 0 |
| AR | 72.76 | 71.16 | 74.45 | 1.000 | 1.541 | 66 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +116.46% | +110.02% … +123.13% | 16/16 |
| n-gram (2, 4) | +26.76% | +17.85% … +35.11% | 15/16 |
| DSpark K3 | +25.31% | +22.55% … +27.98% | 16/16 |
| DFlash2 K4 | +1.69% | -1.56% … +5.09% | 12/16 |
| EAGLE-3 K1 | +76.63% | +72.39% … +81.16% | 16/16 |
| FR32 | +5.27% | +2.90% … +7.78% | 14/16 |
| Python 8K | +3.11% | -0.14% … +6.05% | 12/16 |
| Route once | +4.05% | +0.58% … +7.28% | 12/16 |

Adaptive-DSpark switched vocabularies 1688 times in 134 of 136 responses. It chose Python in 2380 of 3878 rounds. The target accepted 9862 of 15380 proposed tokens.

## Held out for both target models

Each method completed 122 tasks twice for 244 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 155.57 | 155.44 | 155.71 | 2.143 | 0.758 | 96 | 0 / 0 / 0 |
| DFlash2 K4 | 153.24 | 153.79 | 152.70 | 2.111 | 0.766 | 96 | 0 / 0 / 0 |
| Python 8K | 152.24 | 152.05 | 152.43 | 2.097 | 0.773 | 96 | 0 / 0 / 0 |
| Route once | 151.03 | 149.36 | 152.74 | 2.080 | 0.778 | 96 | 0 / 0 / 0 |
| FR32 | 149.27 | 148.71 | 149.83 | 2.056 | 0.785 | 96 | 0 / 0 / 0 |
| DSpark K3 | 124.25 | 123.67 | 124.84 | 1.711 | 0.912 | 96 | 0 / 0 / 0 |
| n-gram (2, 4) | 114.06 | 112.97 | 115.16 | 1.571 | 0.980 | 96 | 0 / 0 / 0 |
| EAGLE-3 K1 | 88.52 | 88.48 | 88.57 | 1.219 | 1.247 | 96 | 0 / 0 / 0 |
| AR | 72.60 | 71.04 | 74.24 | 1.000 | 1.460 | 96 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +114.28% | +109.63% … +120.08% | 16/16 |
| n-gram (2, 4) | +36.40% | +31.11% … +42.14% | 16/16 |
| DSpark K3 | +25.21% | +22.67% … +27.53% | 16/16 |
| DFlash2 K4 | +1.52% | -0.91% … +3.84% | 11/16 |
| EAGLE-3 K1 | +75.74% | +71.74% … +79.49% | 16/16 |
| FR32 | +4.22% | +1.67% … +6.61% | 12/16 |
| Python 8K | +2.19% | -0.53% … +4.79% | 12/16 |
| Route once | +3.01% | +0.20% … +5.60% | 11/16 |

Adaptive-DSpark switched vocabularies 2850 times in 242 of 244 responses. It chose Python in 4282 of 6652 rounds. The target accepted 16610 of 26430 proposed tokens.

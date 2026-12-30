# Qwen3-1.7B · joint measurements of Adaptive-DFlash2 and Adaptive-DSpark

[Paper subset](#paper-subset) · [Full HumanEval](#full-humaneval) · [Study design](../../evaluation/protocols/dflash2.md) · [Interpretation](README.md)

Calibration selected FR32 as the fastest fixed vocabulary and Python as the fastest 8K vocabulary. We locked these choices before testing. All vocabulary variants use DFlash2 unless labeled DSpark.

The difference is 100 × (first method’s TPS / second method’s TPS − 1). The paired bootstrap resamples whole blocks with both passes, using 50,000 draws and seed 20261228. H2 on all 120 prompts is primary. Other intervals are descriptive. Both match AR means both methods reproduced every greedy token ID and stop reason. Throughput includes all responses, including any mismatches.

Decode throughput excludes the first token of each response. Response times include prompt processing. Accepted per round counts consecutive accepted proposals. Output per round counts actual timed tokens. For n-gram, rounds exclude steps without a match. Mismatches and length limits cover both passes. Head shares use all draft rounds. Decision time includes feature extraction and counts reused decisions as zero for Route once.

First-pass quality uses mean sentence chrF2 for translation. The other columns count successes on passage answer matching, completed numeric answers, syntax and function name checks, or the requested Mixed structure. We did not execute generated code.

## Registered test

120 distinct prompts.

| Comparison | TPS change | 95% CI | Pass 1 | Pass 2 | Blocks won | Both match AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 · FR32 / Full | +3.99% | +3.07% … +4.81% | +3.93% | +4.05% | 12/12 | yes |
| H2 · Adaptive-DFlash2 / FR32 | +2.64% | +1.68% … +3.59% | +2.58% | +2.70% | 11/12 | yes |
| H3 · Adaptive-DFlash2 / Route once | +6.82% | +4.94% … +8.56% | +6.84% | +6.81% | 11/12 | yes |
| H4 · Adaptive-DFlash2 / DFlash2 K4 | +6.07% | +5.52% … +6.67% | +6.05% | +6.09% | 12/12 | yes |
| H5 · Adaptive-DFlash2 / Adaptive-DSpark | −4.53% | −5.38% … −3.71% | −4.61% | −4.46% | 0/12 | yes |
| Full / DFlash2 K4 | −0.62% | −0.70% … −0.54% | −0.53% | −0.72% | 0/12 | yes |
| FR32 / DFlash2 K4 | +3.34% | +2.44% … +4.17% | +3.39% | +3.30% | 11/12 | yes |
| Adaptive-DFlash2 / Full + FR32 | +1.71% | +1.18% … +2.20% | +1.71% | +1.71% | 11/12 | yes |
| 8K only / Python | +10.58% | +8.75% … +12.29% | +10.43% | +10.74% | 12/12 | yes |
| Russian / Full | −16.22% | −18.69% … −13.86% | −16.28% | −16.16% | 0/12 | yes |
| Python / Full | −9.11% | −11.09% … −7.03% | −9.18% | −9.05% | 0/12 | yes |
| Spanish / Full | −16.01% | −18.00% … −14.03% | −16.07% | −15.95% | 0/12 | yes |
| Adaptive-DFlash2 / AR | +10.53% | +8.00% … +13.16% | +10.49% | +10.58% | 12/12 | yes |
| Adaptive-DFlash2 / Python | +17.44% | +14.91% … +19.94% | +17.39% | +17.50% | 12/12 | yes |
| Adaptive-DFlash2 / n-gram (2, 4) | −8.67% | −11.64% … −5.28% | −8.71% | −8.64% | 1/12 | yes |
| Adaptive-DFlash2 / DSpark K3 | +19.09% | +18.13% … +20.01% | +19.04% | +19.15% | 12/12 | yes |
| Adaptive-DFlash2 / EAGLE-3 K1 | +22.82% | +20.87% … +24.84% | +22.73% | +22.90% | 12/12 | yes |

| Method | Tokens/s | vs. AR | Mean response, ms | p95, ms | Rounds | Accepted per round | Output per round | ms per round | AR mismatches | At limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| n-gram (2, 4) | 95.34 | 1.210× | 977.9 | 1605.6 | 2900 | — | — | — | 0 | 56 |
| Adaptive-DSpark | 91.21 | 1.158× | 1016.8 | 2030.3 | 10372 | 0.856 | 1.858 | 20.37 | 0 | 56 |
| Adaptive-DFlash2 | 87.08 | 1.105× | 1058.6 | 2159.7 | 10300 | 0.870 | 1.870 | 21.48 | 0 | 56 |
| Full + FR32 | 85.61 | 1.087× | 1074.4 | 2172.7 | 10332 | 0.864 | 1.865 | 21.78 | 0 | 56 |
| FR32 | 84.84 | 1.077× | 1082.9 | 2153.2 | 10628 | 0.812 | 1.813 | 21.37 | 0 | 56 |
| DFlash2 K4 | 82.09 | 1.042× | 1114.6 | 2322.8 | 10188 | 0.891 | 1.891 | 23.04 | 0 | 56 |
| 8K only | 81.99 | 1.041× | 1115.9 | 2198.7 | 11128 | 0.730 | 1.731 | 21.12 | 0 | 56 |
| Full | 81.58 | 1.036× | 1120.7 | 2337.2 | 10188 | 0.891 | 1.891 | 23.18 | 0 | 56 |
| Route once | 81.51 | 1.035× | 1121.5 | 2334.3 | 11152 | 0.727 | 1.728 | 21.19 | 0 | 56 |
| AR | 78.78 | 1.000× | 1155.1 | 1762.3 | — | — | — | — | 0 | 56 |
| Python | 74.14 | 0.941× | 1219.4 | 2371.5 | 12378 | 0.555 | 1.556 | 20.99 | 0 | 56 |
| DSpark K3 | 73.11 | 0.928× | 1234.9 | 2525.9 | 10620 | 0.813 | 1.814 | 24.81 | 0 | 56 |
| EAGLE-3 K1 | 70.90 | 0.900× | 1289.5 | 2121.3 | 14360 | 0.346 | 1.342 | 18.92 | 0 | 56 |
| Spanish | 68.52 | 0.870× | 1308.1 | 2338.2 | 13392 | 0.436 | 1.439 | 21.00 | 0 | 56 |
| Russian | 68.35 | 0.868× | 1311.3 | 2334.1 | 13436 | 0.432 | 1.434 | 20.98 | 0 | 56 |

| Method | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Switches | Responses with switches | Decision, µs per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 3.6 | 18.1 | 31.9 | 14.5 | 31.9 | 3358 | 210/240 | 96.69 |
| Adaptive-DFlash2 | 11.1 | 20.8 | 29.1 | 8.4 | 30.5 | 3760 | 236/240 | 102.75 |
| Full + FR32 | 13.9 | 86.1 | 0.0 | 0.0 | 0.0 | 1556 | 178/240 | 103.03 |
| 8K only | 0.0 | 0.0 | 32.8 | 27.3 | 39.9 | 2300 | 192/240 | 102.93 |
| Route once | 5.2 | 15.3 | 30.2 | 10.3 | 39.0 | 0 | 0/240 | 3.18 |

### By task family

| Tokens/s | Adaptive-DFlash2 | FR32 | Route once | DFlash2 K4 | Adaptive-DSpark | n-gram (2, 4) | AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 167.58 | 161.62 | 160.54 | 164.06 | 174.33 | 114.19 | 78.75 |
| Math | 108.93 | 104.55 | 91.86 | 105.16 | 114.50 | 100.54 | 78.82 |
| Passage QA | 85.36 | 84.67 | 83.67 | 83.40 | 91.26 | 122.18 | 77.82 |
| Translation | 55.97 | 55.09 | 55.89 | 51.40 | 58.46 | 79.23 | 78.89 |

| Adaptive-DFlash2 choices | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flores-en-ru | 0.1 | 1.5 | 95.3 | 1.8 | 1.2 | 1846 |
| flores-es-de | 0.9 | 21.2 | 13.2 | 3.3 | 61.4 | 1926 |
| flores-ru-es | 0.5 | 2.2 | 9.6 | 4.9 | 82.8 | 1580 |
| humaneval-py | 18.8 | 32.3 | 0.3 | 48.6 | 0.0 | 638 |
| mgsm-es | 23.5 | 22.6 | 3.3 | 5.8 | 44.7 | 1028 |
| mgsm-ja | 43.2 | 44.4 | 1.2 | 8.3 | 3.0 | 1208 |
| mgsm-ru | 10.1 | 21.3 | 55.2 | 9.6 | 3.7 | 1126 |
| multiple-js | 10.2 | 68.0 | 0.9 | 20.0 | 0.9 | 450 |
| xquad-de | 20.6 | 43.1 | 6.9 | 2.5 | 26.9 | 320 |
| xquad-ru | 4.5 | 9.0 | 77.5 | 5.6 | 3.4 | 178 |

| Pass 1 | Code | Math | Passage QA | Translation |
| --- | ---: | ---: | ---: | ---: |
| n-gram (2, 4) | 17/24 | 12/36 | 4/24 | 46.26 |
| Adaptive-DSpark | 17/24 | 12/36 | 4/24 | 46.26 |
| Adaptive-DFlash2 | 17/24 | 12/36 | 4/24 | 46.26 |
| Full + FR32 | 17/24 | 12/36 | 4/24 | 46.26 |
| FR32 | 17/24 | 12/36 | 4/24 | 46.26 |
| DFlash2 K4 | 17/24 | 12/36 | 4/24 | 46.26 |
| 8K only | 17/24 | 12/36 | 4/24 | 46.26 |
| Full | 17/24 | 12/36 | 4/24 | 46.26 |
| Route once | 17/24 | 12/36 | 4/24 | 46.26 |
| AR | 17/24 | 12/36 | 4/24 | 46.26 |
| Python | 17/24 | 12/36 | 4/24 | 46.26 |
| DSpark K3 | 17/24 | 12/36 | 4/24 | 46.26 |
| EAGLE-3 K1 | 17/24 | 12/36 | 4/24 | 46.26 |
| Spanish | 17/24 | 12/36 | 4/24 | 46.26 |
| Russian | 17/24 | 12/36 | 4/24 | 46.26 |

## Paper subset

108 distinct prompts after excluding Spanish-to-German translations.

| Comparison | TPS change | 95% CI | Pass 1 | Pass 2 | Blocks won | Both match AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 · FR32 / Full | +3.10% | +2.03% … +4.08% | +3.04% | +3.16% | 11/12 | yes |
| H2 · Adaptive-DFlash2 / FR32 | +3.37% | +2.20% … +4.50% | +3.33% | +3.41% | 11/12 | yes |
| H3 · Adaptive-DFlash2 / Route once | +8.34% | +6.10% … +10.36% | +8.36% | +8.31% | 11/12 | yes |
| H4 · Adaptive-DFlash2 / DFlash2 K4 | +5.92% | +5.31% … +6.52% | +5.91% | +5.92% | 12/12 | yes |
| H5 · Adaptive-DFlash2 / Adaptive-DSpark | −4.52% | −5.56% … −3.50% | −4.57% | −4.47% | 0/12 | yes |
| Full / DFlash2 K4 | −0.62% | −0.70% … −0.54% | −0.53% | −0.71% | 0/12 | yes |
| FR32 / DFlash2 K4 | +2.46% | +1.41% … +3.44% | +2.50% | +2.43% | 10/12 | yes |
| Adaptive-DFlash2 / Full + FR32 | +2.09% | +1.42% … +2.70% | +2.11% | +2.07% | 11/12 | yes |
| 8K only / Python | +12.30% | +10.18% … +14.29% | +12.14% | +12.46% | 12/12 | yes |
| Russian / Full | −19.92% | −22.47% … −17.38% | −19.97% | −19.87% | 0/12 | yes |
| Python / Full | −11.67% | −13.74% … −9.49% | −11.73% | −11.62% | 0/12 | yes |
| Spanish / Full | −19.96% | −21.94% … −17.92% | −20.02% | −19.89% | 0/12 | yes |
| Adaptive-DFlash2 / AR | +20.15% | +17.23% … +22.92% | +20.12% | +20.18% | 12/12 | yes |
| Adaptive-DFlash2 / Python | +20.66% | +17.79% … +23.54% | +20.62% | +20.71% | 12/12 | yes |
| Adaptive-DFlash2 / n-gram (2, 4) | −3.31% | −6.85% … +0.62% | −3.35% | −3.28% | 4/12 | yes |
| Adaptive-DFlash2 / DSpark K3 | +19.72% | +18.38% … +21.01% | +19.68% | +19.76% | 12/12 | yes |
| Adaptive-DFlash2 / EAGLE-3 K1 | +30.28% | +28.15% … +32.41% | +30.19% | +30.37% | 12/12 | yes |

| Method | Tokens/s | vs. AR | Mean response, ms | p95, ms | Rounds | Accepted per round | Output per round | ms per round | AR mismatches | At limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 99.12 | 1.258× | 938.4 | 1959.3 | 8430 | 1.025 | 2.027 | 20.45 | 0 | 52 |
| n-gram (2, 4) | 97.88 | 1.243× | 947.7 | 1541.0 | 2842 | — | — | — | 0 | 52 |
| Adaptive-DFlash2 | 94.64 | 1.201× | 976.2 | 2050.9 | 8374 | 1.040 | 2.040 | 21.56 | 0 | 52 |
| Full + FR32 | 92.70 | 1.177× | 993.7 | 2135.6 | 8432 | 1.026 | 2.026 | 21.86 | 0 | 52 |
| FR32 | 91.55 | 1.162× | 1004.3 | 2132.3 | 8726 | 0.958 | 1.958 | 21.39 | 0 | 52 |
| DFlash2 K4 | 89.35 | 1.134× | 1025.6 | 2218.7 | 8292 | 1.061 | 2.061 | 23.06 | 0 | 52 |
| Full | 88.80 | 1.127× | 1031.1 | 2231.8 | 8292 | 1.061 | 2.061 | 23.21 | 0 | 52 |
| 8K only | 88.08 | 1.118× | 1038.5 | 2077.3 | 9178 | 0.861 | 1.862 | 21.14 | 0 | 52 |
| Route once | 87.35 | 1.109× | 1045.9 | 2160.5 | 9206 | 0.855 | 1.856 | 21.25 | 0 | 52 |
| DSpark K3 | 79.05 | 1.004× | 1141.2 | 2469.7 | 8706 | 0.961 | 1.963 | 24.83 | 0 | 52 |
| AR | 78.77 | 1.000× | 1144.0 | 1759.4 | — | — | — | — | 0 | 52 |
| Python | 78.43 | 0.996× | 1148.9 | 2290.1 | 10370 | 0.646 | 1.648 | 21.01 | 0 | 52 |
| EAGLE-3 K1 | 72.64 | 0.922× | 1251.7 | 2010.0 | 12392 | 0.383 | 1.379 | 18.98 | 0 | 52 |
| Russian | 71.11 | 0.903× | 1252.8 | 2162.0 | 11446 | 0.490 | 1.493 | 20.99 | 0 | 52 |
| Spanish | 71.08 | 0.902× | 1253.1 | 2181.9 | 11442 | 0.491 | 1.493 | 21.01 | 0 | 52 |

| Method | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Switches | Responses with switches | Decision, µs per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 4.3 | 20.1 | 35.7 | 14.0 | 25.9 | 2438 | 186/216 | 97.88 |
| Adaptive-DFlash2 | 13.5 | 20.7 | 32.8 | 9.5 | 23.5 | 2938 | 212/216 | 103.81 |
| Full + FR32 | 16.8 | 83.2 | 0.0 | 0.0 | 0.0 | 1528 | 170/216 | 104.40 |
| 8K only | 0.0 | 0.0 | 36.4 | 32.4 | 31.2 | 1826 | 168/216 | 103.51 |
| Route once | 6.3 | 16.9 | 36.6 | 12.4 | 27.8 | 0 | 0/216 | 3.48 |

## Mixed

12 distinct prompts.

| Comparison | TPS change | 95% CI | Pass 1 | Pass 2 | Blocks won | Both match AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H2 · Adaptive-DFlash2 / FR32 | +6.00% | +3.17% … +9.79% | +6.00% | +6.00% | 11/12 | yes |
| H3 · Adaptive-DFlash2 / Route once | +2.61% | +1.57% … +3.84% | +2.65% | +2.58% | 10/12 | yes |
| H4 · Adaptive-DFlash2 / DFlash2 K4 | +2.40% | +1.47% … +3.41% | +2.42% | +2.38% | 11/12 | yes |
| FR32 / DFlash2 K4 | −3.40% | −7.09% … −0.55% | −3.38% | −3.42% | 4/12 | yes |
| Adaptive-DFlash2 / Full + FR32 | +1.02% | +0.00% … +2.27% | +0.97% | +1.07% | 8/12 | yes |
| 8K only / Python | +10.96% | +6.88% … +15.58% | +11.03% | +10.89% | 12/12 | yes |
| Adaptive-DFlash2 / AR | +40.75% | +33.66% … +47.50% | +40.69% | +40.82% | 12/12 | yes |
| Adaptive-DFlash2 / Python | +19.37% | +14.92% … +24.25% | +19.38% | +19.35% | 12/12 | yes |

| Method | Tokens/s | vs. AR | Mean response, ms | p95, ms | Rounds | Accepted per round | Output per round | ms per round | AR mismatches | At limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DFlash2 | 109.73 | 1.408× | 3353.2 | 4577.5 | 3464 | 1.419 | 2.419 | 22.04 | 0 | 4 |
| Full + FR32 | 108.62 | 1.393× | 3385.7 | 4548.5 | 3446 | 1.431 | 2.431 | 22.38 | 0 | 4 |
| DFlash2 K4 | 107.16 | 1.375× | 3429.6 | 4656.4 | 3348 | 1.502 | 2.502 | 23.35 | 0 | 4 |
| Route once | 106.94 | 1.372× | 3436.4 | 4682.1 | 3448 | 1.430 | 2.430 | 22.72 | 0 | 4 |
| FR32 | 103.52 | 1.328× | 3544.2 | 4729.8 | 3734 | 1.243 | 2.244 | 21.68 | 0 | 4 |
| 8K only | 102.00 | 1.308× | 3594.1 | 4888.1 | 3832 | 1.186 | 2.186 | 21.43 | 0 | 4 |
| Python | 91.93 | 1.179× | 3969.2 | 5068.5 | 4282 | 0.957 | 1.957 | 21.28 | 0 | 4 |
| AR | 77.96 | 1.000× | 4649.1 | 6748.7 | — | — | — | — | 0 | 4 |

| Method | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Switches | Responses with switches | Decision, µs per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DFlash2 | 22.3 | 24.0 | 16.6 | 17.1 | 20.0 | 1802 | 24/24 | 107.67 |
| Full + FR32 | 30.2 | 69.8 | 0.0 | 0.0 | 0.0 | 1110 | 24/24 | 107.08 |
| Route once | 58.5 | 41.5 | 0.0 | 0.0 | 0.0 | 0 | 0/24 | 1.02 |
| 8K only | 0.0 | 0.0 | 23.7 | 49.7 | 26.6 | 1032 | 24/24 | 103.30 |

### Adaptive-DFlash2 choices by response region on pass 1

| Region of first token after anchor | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Explanation | 16.1 | 13.3 | 30.8 | 2.8 | 37.0 | 571 |
| Python block | 36.5 | 33.5 | 1.0 | 24.9 | 4.1 | 197 |
| Walkthrough | 24.8 | 25.1 | 10.5 | 24.1 | 15.4 | 825 |
| Outside labeled regions | 50.0 | 50.0 | 0.0 | 0.0 | 0.0 | 2 |

| Pass 1 | Mixed |
| --- | ---: |
| Adaptive-DFlash2 | 11/12 |
| Full + FR32 | 11/12 |
| DFlash2 K4 | 11/12 |
| Route once | 11/12 |
| FR32 | 11/12 |
| 8K only | 11/12 |
| Python | 11/12 |
| AR | 11/12 |

## HumanEval excluding training and calibration tasks

134 distinct prompts.

| Comparison | TPS change | 95% CI | Pass 1 | Pass 2 | Blocks won | Both match AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H2 · Adaptive-DFlash2 / FR32 | +4.83% | +3.39% … +6.24% | +4.89% | +4.77% | 15/16 | yes |
| H3 · Adaptive-DFlash2 / Route once | +4.85% | +3.37% … +6.32% | +4.89% | +4.82% | 15/16 | yes |
| H4 · Adaptive-DFlash2 / DFlash2 K4 | +2.96% | +2.06% … +3.90% | +2.97% | +2.96% | 15/16 | yes |
| H5 · Adaptive-DFlash2 / Adaptive-DSpark | −1.06% | −2.44% … +0.20% | −1.06% | −1.06% | 7/16 | yes |
| FR32 / DFlash2 K4 | −1.78% | −3.09% … −0.33% | −1.83% | −1.74% | 6/16 | yes |
| Adaptive-DFlash2 / AR | +112.74% | +108.72% … +117.19% | +112.77% | +112.70% | 16/16 | yes |
| Adaptive-DFlash2 / Python | +6.70% | +5.47% … +7.96% | +6.72% | +6.68% | 16/16 | yes |
| Adaptive-DFlash2 / n-gram (2, 4) | +35.74% | +30.82% … +40.67% | +35.78% | +35.71% | 16/16 | yes |
| Adaptive-DFlash2 / DSpark K3 | +27.89% | +25.99% … +29.94% | +27.91% | +27.88% | 16/16 | yes |
| Adaptive-DFlash2 / EAGLE-3 K1 | +79.78% | +76.92% … +82.92% | +79.79% | +79.77% | 16/16 | yes |

| Method | Tokens/s | vs. AR | Mean response, ms | p95, ms | Rounds | Accepted per round | Output per round | ms per round | AR mismatches | At limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 168.98 | 2.150× | 708.1 | 1006.4 | 7318 | 2.518 | 3.522 | 20.84 | 0 | 106 |
| Adaptive-DFlash2 | 167.19 | 2.127× | 714.1 | 1062.3 | 6996 | 2.681 | 3.684 | 22.04 | 0 | 106 |
| DFlash2 K4 | 162.38 | 2.066× | 731.1 | 1083.9 | 6784 | 2.797 | 3.800 | 23.40 | 0 | 106 |
| FR32 | 159.49 | 2.029× | 741.9 | 1079.8 | 7462 | 2.452 | 3.454 | 21.66 | 0 | 106 |
| Route once | 159.45 | 2.029× | 742.0 | 1075.3 | 7424 | 2.470 | 3.472 | 21.77 | 0 | 106 |
| Python | 156.70 | 1.994× | 752.6 | 1125.7 | 7722 | 2.334 | 3.338 | 21.30 | 0 | 106 |
| DSpark K3 | 130.73 | 1.663× | 874.7 | 1226.4 | 7882 | 2.269 | 3.270 | 25.02 | 0 | 106 |
| n-gram (2, 4) | 123.16 | 1.567× | 919.3 | 1607.5 | 5340 | — | — | — | 0 | 106 |
| EAGLE-3 K1 | 92.99 | 1.183× | 1191.3 | 1639.3 | 14506 | 0.781 | 1.777 | 19.11 | 0 | 106 |
| AR | 78.59 | 1.000× | 1362.4 | 1843.4 | — | — | — | — | 0 | 106 |

| Method | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Switches | Responses with switches | Decision, µs per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 7.4 | 25.0 | 1.2 | 63.4 | 3.0 | 3160 | 266/268 | 103.20 |
| Adaptive-DFlash2 | 17.8 | 39.7 | 0.3 | 42.1 | 0.1 | 3912 | 268/268 | 111.41 |
| Route once | 5.0 | 95.0 | 0.0 | 0.0 | 0.0 | 0 | 0/268 | 5.17 |

| Pass 1 | Code |
| --- | ---: |
| Adaptive-DSpark | 80/134 |
| Adaptive-DFlash2 | 80/134 |
| DFlash2 K4 | 80/134 |
| FR32 | 80/134 |
| Route once | 80/134 |
| Python | 80/134 |
| DSpark K3 | 80/134 |
| n-gram (2, 4) | 80/134 |
| EAGLE-3 K1 | 80/134 |
| AR | 80/134 |

## Full HumanEval

164 distinct prompts.

| Comparison | TPS change | 95% CI | Pass 1 | Pass 2 | Blocks won | Both match AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H2 · Adaptive-DFlash2 / FR32 | +5.63% | +4.26% … +6.91% | +5.69% | +5.56% | 15/16 | yes |
| H3 · Adaptive-DFlash2 / Route once | +5.70% | +4.27% … +7.01% | +5.71% | +5.68% | 15/16 | yes |
| H4 · Adaptive-DFlash2 / DFlash2 K4 | +3.25% | +2.49% … +4.06% | +3.25% | +3.25% | 16/16 | yes |
| H5 · Adaptive-DFlash2 / Adaptive-DSpark | −1.14% | −2.25% … −0.12% | −1.15% | −1.13% | 6/16 | yes |
| FR32 / DFlash2 K4 | −2.25% | −3.43% … −0.91% | −2.31% | −2.19% | 5/16 | yes |
| Adaptive-DFlash2 / AR | +116.03% | +111.84% … +120.56% | +116.07% | +115.98% | 16/16 | yes |
| Adaptive-DFlash2 / Python | +6.81% | +5.43% … +8.21% | +6.81% | +6.80% | 16/16 | yes |
| Adaptive-DFlash2 / n-gram (2, 4) | +34.62% | +30.06% … +39.44% | +34.65% | +34.59% | 16/16 | yes |
| Adaptive-DFlash2 / DSpark K3 | +29.01% | +27.30% … +30.86% | +29.02% | +29.01% | 16/16 | yes |
| Adaptive-DFlash2 / EAGLE-3 K1 | +81.56% | +78.83% … +84.43% | +81.56% | +81.56% | 16/16 | yes |

| Method | Tokens/s | vs. AR | Mean response, ms | p95, ms | Rounds | Accepted per round | Output per round | ms per round | AR mismatches | At limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 171.74 | 2.185× | 702.4 | 996.2 | 8900 | 2.573 | 3.577 | 20.83 | 0 | 138 |
| Adaptive-DFlash2 | 169.79 | 2.160× | 708.9 | 1017.7 | 8518 | 2.735 | 3.738 | 22.01 | 0 | 138 |
| DFlash2 K4 | 164.44 | 2.092× | 727.4 | 1031.8 | 8278 | 2.844 | 3.846 | 23.39 | 0 | 138 |
| FR32 | 160.74 | 2.045× | 741.0 | 1042.9 | 9148 | 2.478 | 3.480 | 21.65 | 0 | 138 |
| Route once | 160.64 | 2.044× | 741.4 | 1045.2 | 9112 | 2.492 | 3.494 | 21.75 | 0 | 138 |
| Python | 158.97 | 2.023× | 747.7 | 1111.0 | 9406 | 2.381 | 3.385 | 21.29 | 0 | 138 |
| DSpark K3 | 131.60 | 1.674× | 874.8 | 1197.3 | 9672 | 2.290 | 3.292 | 25.01 | 0 | 138 |
| n-gram (2, 4) | 126.12 | 1.605× | 906.3 | 1599.0 | 6668 | — | — | — | 0 | 138 |
| EAGLE-3 K1 | 93.52 | 1.190× | 1192.7 | 1637.8 | 17836 | 0.789 | 1.785 | 19.09 | 0 | 138 |
| AR | 78.59 | 1.000× | 1371.9 | 1842.7 | — | — | — | — | 0 | 138 |

| Method | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Switches | Responses with switches | Decision, µs per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 7.4 | 23.8 | 1.8 | 63.3 | 3.7 | 3900 | 326/328 | 103.48 |
| Adaptive-DFlash2 | 17.6 | 38.4 | 0.4 | 43.3 | 0.3 | 4730 | 328/328 | 111.60 |
| Route once | 4.1 | 95.2 | 0.0 | 0.7 | 0.0 | 0 | 0/328 | 5.16 |

| Pass 1 | Code |
| --- | ---: |
| Adaptive-DSpark | 95/164 |
| Adaptive-DFlash2 | 95/164 |
| DFlash2 K4 | 95/164 |
| FR32 | 95/164 |
| Route once | 95/164 |
| Python | 95/164 |
| DSpark K3 | 95/164 |
| n-gram (2, 4) | 95/164 |
| EAGLE-3 K1 | 95/164 |
| AR | 95/164 |

## HumanEval excluding all prior panels

68 distinct prompts.

| Comparison | TPS change | 95% CI | Pass 1 | Pass 2 | Blocks won | Both match AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H2 · Adaptive-DFlash2 / FR32 | +6.20% | +3.88% … +8.49% | +6.25% | +6.15% | 14/16 | yes |
| H3 · Adaptive-DFlash2 / Route once | +6.18% | +3.78% … +8.55% | +6.24% | +6.13% | 14/16 | yes |
| H4 · Adaptive-DFlash2 / DFlash2 K4 | +3.03% | +1.54% … +4.31% | +3.03% | +3.02% | 13/16 | yes |
| H5 · Adaptive-DFlash2 / Adaptive-DSpark | −0.83% | −2.84% … +1.11% | −0.79% | −0.87% | 7/16 | yes |
| FR32 / DFlash2 K4 | −2.99% | −5.25% … −0.72% | −3.03% | −2.94% | 6/16 | yes |
| Adaptive-DFlash2 / AR | +114.38% | +108.22% … +120.56% | +114.44% | +114.32% | 16/16 | yes |
| Adaptive-DFlash2 / Python | +7.62% | +5.04% … +10.11% | +7.65% | +7.58% | 13/16 | yes |
| Adaptive-DFlash2 / n-gram (2, 4) | +28.69% | +20.38% … +36.60% | +28.75% | +28.62% | 15/16 | yes |
| Adaptive-DFlash2 / DSpark K3 | +28.33% | +25.87% … +30.88% | +28.31% | +28.35% | 16/16 | yes |
| Adaptive-DFlash2 / EAGLE-3 K1 | +80.37% | +76.18% … +84.76% | +80.37% | +80.36% | 16/16 | yes |

| Method | Tokens/s | vs. AR | Mean response, ms | p95, ms | Rounds | Accepted per round | Output per round | ms per round | AR mismatches | At limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 169.82 | 2.162× | 740.3 | 996.9 | 3878 | 2.543 | 3.548 | 20.89 | 0 | 66 |
| Adaptive-DFlash2 | 168.41 | 2.144× | 745.2 | 1080.5 | 3694 | 2.720 | 3.725 | 22.12 | 0 | 66 |
| DFlash2 K4 | 163.46 | 2.081× | 763.4 | 1117.4 | 3592 | 2.826 | 3.831 | 23.44 | 0 | 66 |
| Route once | 158.60 | 2.019× | 782.4 | 1092.8 | 3976 | 2.456 | 3.461 | 21.82 | 0 | 66 |
| FR32 | 158.58 | 2.019× | 782.4 | 1092.7 | 4000 | 2.436 | 3.440 | 21.69 | 0 | 66 |
| Python | 156.49 | 1.992× | 790.9 | 1132.3 | 4122 | 2.332 | 3.338 | 21.33 | 0 | 66 |
| DSpark K3 | 131.23 | 1.671× | 915.5 | 1246.4 | 4188 | 2.284 | 3.286 | 25.04 | 0 | 66 |
| n-gram (2, 4) | 130.87 | 1.666× | 917.0 | 1612.3 | 2842 | — | — | — | 0 | 66 |
| EAGLE-3 K1 | 93.37 | 1.189× | 1249.4 | 1639.9 | 7702 | 0.787 | 1.787 | 19.13 | 0 | 66 |
| AR | 78.55 | 1.000× | 1432.1 | 1844.2 | — | — | — | — | 0 | 66 |

| Method | Full, % | FR32, % | Russian, % | Python, % | Spanish, % | Switches | Responses with switches | Decision, µs per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 7.6 | 27.6 | 1.1 | 61.4 | 2.3 | 1688 | 134/136 | 103.38 |
| Adaptive-DFlash2 | 19.4 | 40.1 | 0.1 | 40.3 | 0.1 | 2070 | 136/136 | 112.04 |
| Route once | 6.0 | 94.0 | 0.0 | 0.0 | 0.0 | 0 | 0/136 | 4.97 |

| Pass 1 | Code |
| --- | ---: |
| Adaptive-DSpark | 34/68 |
| Adaptive-DFlash2 | 34/68 |
| DFlash2 K4 | 34/68 |
| Route once | 34/68 |
| FR32 | 34/68 |
| Python | 34/68 |
| DSpark K3 | 34/68 |
| n-gram (2, 4) | 34/68 |
| EAGLE-3 K1 | 34/68 |
| AR | 34/68 |

## Differences from AR

Pass and position numbers start at one. Methods share a row when the first difference, output lengths and stop reasons coincide. A missing ID marks the end of the sequence. Each panel appears once, with its subsets omitted here.

### Calibration

| Task | Methods | Pass | Position | AR ID | Method ID | AR length | Length | AR stop | Stop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mgsm-ja/131 | DFlash2 K4, Full, FR32, Russian, Python, Spanish | 1 | 81 | 16 | 5373 | 117 | 123 | eos | eos |

### Policy validation on calibration prompts

| Task | Methods | Pass | Position | AR ID | Method ID | AR length | Length | AR stop | Stop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mgsm-ja/131 | DFlash2 K4, FR32, Fixed with router overhead, DSpark weights, Route once, Adaptive-DFlash2, Full + FR32, 8K only | 1 | 81 | 16 | 5373 | 117 | 123 | eos | eos |
